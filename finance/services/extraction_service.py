from __future__ import annotations

import base64
import io
import json
import re
from typing import Any

import pypdfium2 as pdfium
from anthropic import Anthropic
from openai import OpenAI
from pydantic import ValidationError

from logic_engine import InvoiceExtraction, score_extraction_completeness


class ExtractionError(Exception):
    pass


def render_pdf_to_images(pdf_bytes: bytes, max_pages: int = 4) -> list[bytes]:
    pdf = pdfium.PdfDocument(pdf_bytes)
    images: list[bytes] = []
    page_count = min(len(pdf), max_pages)
    for i in range(page_count):
        page = pdf[i]
        bitmap = page.render(scale=2.0)
        pil = bitmap.to_pil()
        buffer = io.BytesIO()
        pil.save(buffer, format="PNG")
        images.append(buffer.getvalue())
    return images


def file_to_images(file_name: str, file_bytes: bytes) -> list[bytes]:
    if file_name.lower().endswith(".pdf"):
        return render_pdf_to_images(file_bytes)
    return [file_bytes]


def _schema_hint() -> str:
    return json.dumps(InvoiceExtraction.model_json_schema(), indent=2)


def extract_with_openai(images: list[bytes], model: str, api_key: str) -> InvoiceExtraction:
    if not api_key:
        raise ExtractionError("OPENAI_API_KEY is missing.")

    if api_key.startswith("sk-or-v1-"):
        client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")
    else:
        client = OpenAI(api_key=api_key)
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Extract invoice data and return strict JSON matching the schema exactly. "
                "Use gst_rate as decimal (e.g., 0.18). Extract all line items."
            ),
        }
    ]

    for img in images:
        b64 = base64.b64encode(img).decode("utf-8")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

    response = client.chat.completions.create(
        model=model,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a forensic AP extraction engine. Return valid JSON only.\n"
                    f"Schema:\n{_schema_hint()}"
                ),
            },
            {"role": "user", "content": content},
        ],
        temperature=0,
        max_tokens=4000,
    )
    raw = response.choices[0].message.content or "{}"
    data = json.loads(raw)
    return InvoiceExtraction.model_validate(data)


def extract_with_anthropic(images: list[bytes], model: str, api_key: str) -> InvoiceExtraction:
    if not api_key:
        raise ExtractionError("ANTHROPIC_API_KEY is missing.")

    client = Anthropic(api_key=api_key)
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Extract invoice data and return JSON only. "
                "Use gst_rate as decimal and include all line items."
            ),
        }
    ]

    for img in images:
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.b64encode(img).decode("utf-8"),
                },
            }
        )

    content.append({"type": "text", "text": f"Schema:\n{_schema_hint()}"})

    response = client.messages.create(
        model=model,
        max_tokens=3000,
        temperature=0,
        messages=[{"role": "user", "content": content}],
    )

    raw = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
    cleaned = raw.strip().removeprefix("```json").removesuffix("```").strip()
    if not cleaned.startswith("{"):
        match = re.search(r"\{[\s\S]*\}", cleaned)
        cleaned = match.group(0) if match else cleaned

    data = json.loads(cleaned)
    return InvoiceExtraction.model_validate(data)


def run_structured_extraction(
    images: list[bytes],
    provider: str,
    model_name: str,
    api_key: str,
    min_confidence: float = 0.95,
    max_attempts: int = 2,
) -> tuple[InvoiceExtraction, float, int]:
    last_err: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            if provider == "OpenAI":
                invoice = extract_with_openai(images, model_name, api_key)
            elif provider == "Anthropic":
                invoice = extract_with_anthropic(images, model_name, api_key)
            else:
                raise ExtractionError(f"Unsupported provider: {provider}")

            model_conf = float(invoice.extraction_confidence or 0.0)
            rule_conf = score_extraction_completeness(invoice)
            final_conf = max(model_conf, rule_conf)
            invoice.extraction_confidence = final_conf

            if final_conf >= min_confidence or attempt == max_attempts:
                return invoice, final_conf, attempt
        except (ValidationError, json.JSONDecodeError, ExtractionError) as err:
            last_err = err
            if attempt == max_attempts:
                raise ExtractionError(str(err)) from err
        except Exception as err:
            # Provider SDK errors (e.g., invalid API keys, quota limits, timeouts)
            # are normalized so the API can return a clean, actionable message.
            last_err = err
            if attempt == max_attempts:
                raise ExtractionError(f"Provider request failed: {err}") from err

    if last_err is not None:
        raise ExtractionError(str(last_err)) from last_err
    raise ExtractionError("Extraction failed without a detailed error.")
