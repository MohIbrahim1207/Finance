from __future__ import annotations

import base64
import io
import json
import os
import re
import sqlite3
from datetime import datetime
from typing import Any

import pandas as pd
import pypdfium2 as pdfium
import streamlit as st
from anthropic import Anthropic
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError
from supabase import Client, create_client

from logic_engine import (
    DEFAULT_HSN_TAX_RATES,
    DEFAULT_RATE_CARD,
    InvoiceExtraction,
    audit_invoice,
    detect_price_creep,
    score_extraction_completeness,
)

DB_PATH = "vendor_leakage.db"
load_dotenv()


def init_sqlite(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS invoices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_file TEXT,
            vendor_name TEXT,
            invoice_number TEXT,
            invoice_date TEXT,
            currency TEXT,
            total_printed REAL,
            billed_amount REAL,
            audited_amount REAL,
            recovery_potential REAL,
            extraction_confidence REAL,
            created_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS line_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            invoice_id INTEGER,
            description TEXT,
            quantity REAL,
            unit_rate REAL,
            uom TEXT,
            hsn_code TEXT,
            gst_rate REAL,
            line_total_printed REAL,
            line_total_audited REAL,
            FOREIGN KEY(invoice_id) REFERENCES invoices(id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS flags (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            invoice_id INTEGER,
            flag_type TEXT,
            severity TEXT,
            message TEXT,
            confidence REAL,
            line_index INTEGER,
            amount_impact REAL,
            FOREIGN KEY(invoice_id) REFERENCES invoices(id)
        )
        """
    )
    conn.commit()
    return conn


def get_supabase_client() -> Client | None:
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_KEY") or os.getenv("SUPABASE_ANON_KEY")
    if not url or not key:
        return None
    return create_client(url, key)


def render_pdf_to_images(pdf_bytes: bytes, max_pages: int = 4) -> list[bytes]:
    pdf = pdfium.PdfDocument(pdf_bytes)
    images: list[bytes] = []
    page_count = min(len(pdf), max_pages)
    for i in range(page_count):
        page = pdf[i]
        bitmap = page.render(scale=2.0)
        pil = bitmap.to_pil()
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        images.append(buf.getvalue())
    return images


def file_to_images(file_name: str, file_bytes: bytes) -> list[bytes]:
    if file_name.lower().endswith(".pdf"):
        return render_pdf_to_images(file_bytes)
    return [file_bytes]


def _schema_hint() -> str:
    return json.dumps(InvoiceExtraction.model_json_schema(), indent=2)


def extract_with_openai(images: list[bytes], model: str, api_key: str) -> InvoiceExtraction:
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
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"},
            }
        )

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
            else:
                invoice = extract_with_anthropic(images, model_name, api_key)

            model_conf = float(invoice.extraction_confidence or 0.0)
            rule_conf = score_extraction_completeness(invoice)
            final_conf = max(model_conf, rule_conf)
            invoice.extraction_confidence = final_conf

            if final_conf >= min_confidence or attempt == max_attempts:
                return invoice, final_conf, attempt
        except (ValidationError, json.JSONDecodeError) as err:
            last_err = err
            if attempt == max_attempts:
                raise

    if last_err is not None:
        raise last_err
    raise RuntimeError("Extraction failed without a detailed error.")


def save_sqlite(conn: sqlite3.Connection, source_file: str, invoice: InvoiceExtraction, audit: Any) -> int:
    now = datetime.utcnow().isoformat()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO invoices (
            source_file, vendor_name, invoice_number, invoice_date, currency, total_printed,
            billed_amount, audited_amount, recovery_potential, extraction_confidence, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            source_file,
            invoice.vendor_name,
            invoice.invoice_number,
            invoice.invoice_date.isoformat(),
            invoice.currency,
            invoice.total_printed,
            audit.billed_amount,
            audit.audited_amount,
            audit.recovery_potential,
            invoice.extraction_confidence,
            now,
        ),
    )
    invoice_id = cur.lastrowid

    for idx, item in enumerate(invoice.line_items):
        audited_line_total = None
        if idx < len(audit.line_breakdown):
            audited_line_total = audit.line_breakdown[idx]["line_total_audited"]
        cur.execute(
            """
            INSERT INTO line_items (
                invoice_id, description, quantity, unit_rate, uom, hsn_code, gst_rate,
                line_total_printed, line_total_audited
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                invoice_id,
                item.description,
                item.quantity,
                item.unit_rate,
                item.uom,
                item.hsn_code,
                item.gst_rate,
                item.line_total_printed,
                audited_line_total,
            ),
        )

    for flag in audit.flags:
        cur.execute(
            """
            INSERT INTO flags (
                invoice_id, flag_type, severity, message, confidence, line_index, amount_impact
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                invoice_id,
                flag.flag_type,
                flag.severity,
                flag.message,
                flag.confidence,
                flag.line_index,
                flag.amount_impact,
            ),
        )

    conn.commit()
    return int(invoice_id)


def save_supabase(
    sb: Client,
    source_file: str,
    invoice: InvoiceExtraction,
    audit: Any,
) -> None:
    payload = {
        "source_file": source_file,
        "vendor_name": invoice.vendor_name,
        "invoice_number": invoice.invoice_number,
        "invoice_date": invoice.invoice_date.isoformat(),
        "currency": invoice.currency,
        "total_printed": invoice.total_printed,
        "billed_amount": audit.billed_amount,
        "audited_amount": audit.audited_amount,
        "recovery_potential": audit.recovery_potential,
        "extraction_confidence": invoice.extraction_confidence,
    }
    result = sb.table("invoices").insert(payload).execute()
    invoice_id = result.data[0]["id"]

    line_payloads = []
    for idx, item in enumerate(invoice.line_items):
        audited_line_total = None
        if idx < len(audit.line_breakdown):
            audited_line_total = audit.line_breakdown[idx]["line_total_audited"]
        line_payloads.append(
            {
                "invoice_id": invoice_id,
                "description": item.description,
                "quantity": item.quantity,
                "unit_rate": item.unit_rate,
                "uom": item.uom,
                "hsn_code": item.hsn_code,
                "gst_rate": item.gst_rate,
                "line_total_printed": item.line_total_printed,
                "line_total_audited": audited_line_total,
            }
        )
    if line_payloads:
        sb.table("line_items").insert(line_payloads).execute()

    flag_payloads = [
        {
            "invoice_id": invoice_id,
            "flag_type": f.flag_type,
            "severity": f.severity,
            "message": f.message,
            "confidence": f.confidence,
            "line_index": f.line_index,
            "amount_impact": f.amount_impact,
        }
        for f in audit.flags
    ]
    if flag_payloads:
        sb.table("flags").insert(flag_payloads).execute()


def fetch_history_sqlite(conn: sqlite3.Connection) -> pd.DataFrame:
    query = """
        SELECT i.vendor_name, i.invoice_date, l.description, l.unit_rate
        FROM line_items l
        JOIN invoices i ON i.id = l.invoice_id
        WHERE l.unit_rate IS NOT NULL
    """
    return pd.read_sql_query(query, conn)


def display_audit(invoice: InvoiceExtraction, audit: Any) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Billed Amount", f"{audit.billed_amount:,.2f}")
    c2.metric("Audited Amount", f"{audit.audited_amount:,.2f}")
    c3.metric("Recovery Potential", f"{audit.recovery_potential:,.2f}")
    st.caption(f"Extraction confidence: {invoice.extraction_confidence:.0%}")

    st.subheader("Line Audit Breakdown")
    st.dataframe(pd.DataFrame(audit.line_breakdown), use_container_width=True)

    st.subheader("Flagged Discrepancies")
    if audit.flags:
        flags_df = pd.DataFrame(
            [
                {
                    "flag_type": f.flag_type,
                    "severity": f.severity,
                    "message": f.message,
                    "confidence": round(f.confidence, 2),
                    "line_index": f.line_index,
                    "amount_impact": round(f.amount_impact, 2),
                }
                for f in audit.flags
            ]
        )
        st.dataframe(flags_df, use_container_width=True)
    else:
        st.success("No leakage flags detected for this invoice.")


def main() -> None:
    st.set_page_config(page_title="Vendor Leakage Detection", layout="wide")
    st.title("Vendor Leakage Detection")
    st.write("Forensic invoice audit using multi-modal extraction + deterministic audit math.")

    conn = init_sqlite()
    sb = get_supabase_client()

    st.sidebar.header("Model Setup")
    provider = st.sidebar.selectbox("Vision Provider", ["OpenAI", "Anthropic"])
    openai_model = st.sidebar.text_input("OpenAI Model", value="gpt-4.1")
    anthropic_model = st.sidebar.text_input("Anthropic Model", value="claude-3-5-sonnet-latest")
    api_key_default = os.getenv("OPENAI_API_KEY") if provider == "OpenAI" else os.getenv("ANTHROPIC_API_KEY")
    api_key = st.sidebar.text_input("API Key", value=api_key_default or "", type="password")
    use_supabase = st.sidebar.toggle("Write to Supabase", value=False, disabled=sb is None)

    st.sidebar.header("Audit Rules")
    hsn_json = st.sidebar.text_area("HSN Tax Dictionary (JSON)", value=json.dumps(DEFAULT_HSN_TAX_RATES, indent=2))
    rate_card_json = st.sidebar.text_area("Standard Rate Card (JSON)", value=json.dumps(DEFAULT_RATE_CARD, indent=2))

    try:
        hsn_tax_rates = {str(k): float(v) for k, v in json.loads(hsn_json).items()}
        standard_rate_card = json.loads(rate_card_json)
    except Exception as err:
        st.error(f"Invalid JSON in rule configuration: {err}")
        return

    files = st.file_uploader(
        "Upload invoice PDFs/images",
        type=["pdf", "png", "jpg", "jpeg", "webp", "tiff"],
        accept_multiple_files=True,
    )

    if st.button("Run Leakage Audit", type="primary", disabled=not files):
        if not api_key:
            st.error("API key is required.")
            return

        grand_billed = 0.0
        grand_audited = 0.0
        grand_recovery = 0.0

        for file in files or []:
            st.divider()
            st.subheader(f"File: {file.name}")
            raw = file.read()
            images = file_to_images(file.name, raw)

            try:
                with st.spinner(f"Extracting fields from {file.name}..."):
                    model_name = openai_model if provider == "OpenAI" else anthropic_model
                    invoice, extracted_confidence, attempt_count = run_structured_extraction(
                        images=images,
                        provider=provider,
                        model_name=model_name,
                        api_key=api_key,
                        min_confidence=0.95,
                        max_attempts=2,
                    )
            except (ValidationError, json.JSONDecodeError) as err:
                st.error(f"Extraction schema validation failed for {file.name}: {err}")
                continue
            except Exception as err:
                st.error(f"Model extraction failed for {file.name}: {err}")
                continue

            if attempt_count > 1:
                st.info(f"Extraction retried {attempt_count} times to meet confidence threshold.")
            if extracted_confidence < 0.95:
                st.warning(
                    "Extraction confidence remained below 95% after retries. "
                    "Review extracted fields before taking recovery action."
                )

            audit = audit_invoice(invoice, hsn_tax_rates=hsn_tax_rates, standard_rate_card=standard_rate_card)
            display_audit(invoice, audit)

            save_sqlite(conn, file.name, invoice, audit)
            if use_supabase and sb is not None:
                try:
                    save_supabase(sb, file.name, invoice, audit)
                except Exception as err:
                    st.warning(f"Supabase write failed: {err}")

            grand_billed += audit.billed_amount
            grand_audited += audit.audited_amount
            grand_recovery += audit.recovery_potential

        st.divider()
        st.subheader("Portfolio Summary")
        p1, p2, p3 = st.columns(3)
        p1.metric("Total Billed", f"{grand_billed:,.2f}")
        p2.metric("Total Audited", f"{grand_audited:,.2f}")
        p3.metric("Total Recovery Potential", f"{grand_recovery:,.2f}")

    st.divider()
    st.subheader("Historical Price Trend (Price Creep)")
    history = fetch_history_sqlite(conn)
    if history.empty:
        st.info("No historical records yet. Audit invoices to populate trend analysis.")
        return

    vendors = sorted(history["vendor_name"].dropna().unique().tolist())
    selected_vendor = st.selectbox("Vendor", vendors)
    trend = detect_price_creep(history, selected_vendor, threshold=0.07)
    if trend.empty:
        st.info("No trend rows available for this vendor.")
        return

    st.line_chart(
        trend.sort_values("invoice_date").pivot_table(
            index="invoice_date", columns="description", values="unit_rate", aggfunc="mean"
        )
    )

    flagged_creep = trend[trend["creep_flag"] == True]  # noqa: E712
    if not flagged_creep.empty:
        st.warning("Price creep alerts detected (current unit rate above rolling baseline).")
        st.dataframe(
            flagged_creep[
                [
                    "invoice_date",
                    "description",
                    "unit_rate",
                    "rolling_avg_rate",
                    "price_creep_pct",
                ]
            ],
            use_container_width=True,
        )
    else:
        st.success("No significant price creep for selected vendor.")


if __name__ == "__main__":
    main()
