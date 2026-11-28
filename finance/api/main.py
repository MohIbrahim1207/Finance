from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from config import settings
from logic_engine import DEFAULT_HSN_TAX_RATES, DEFAULT_RATE_CARD, audit_invoice
from services.extraction_service import ExtractionError, file_to_images, run_structured_extraction
from services.persistence_service import (
    fetch_dashboard_summary,
    fetch_ingestion_runs,
    fetch_recent_invoices,
    init_sqlite,
    save_ingestion_run,
    save_sqlite,
)
from services.public_data_ingestion import PublicDataIngestionError, fetch_public_records


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.conn = init_sqlite(settings.db_path)
    yield
    app.state.conn.close()


app = FastAPI(title=settings.app_name, lifespan=lifespan)
templates = Jinja2Templates(directory="frontend/templates")
app.mount("/static", StaticFiles(directory="frontend/static"), name="static")
ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tiff", ".tif"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "app_name": settings.app_name})


@app.post(f"{settings.api_prefix}/process")
async def process_invoice(
    request: Request,
    file: UploadFile = File(...),
    provider: str = Form("OpenAI"),
    model_name: str = Form("gpt-4.1"),
    min_confidence: float = Form(0.95),
    hsn_tax_rates_json: str | None = Form(None),
    rate_card_json: str | None = Form(None),
) -> dict[str, Any]:
    file_name = file.filename or "invoice"
    suffix = "." + file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{suffix or 'unknown'}'. "
                "Upload PDF or image invoices only (.pdf, .png, .jpg, .jpeg, .webp, .tiff)."
            ),
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    api_key = settings.openai_api_key if provider == "OpenAI" else settings.anthropic_api_key
    if not api_key:
        raise HTTPException(status_code=400, detail=f"API key missing for provider {provider}.")

    hsn_tax_rates = DEFAULT_HSN_TAX_RATES
    standard_rate_card = DEFAULT_RATE_CARD

    try:
        if hsn_tax_rates_json:
            hsn_tax_rates = {str(k): float(v) for k, v in json.loads(hsn_tax_rates_json).items()}
        if rate_card_json:
            standard_rate_card = json.loads(rate_card_json)
    except Exception as err:
        raise HTTPException(status_code=400, detail=f"Invalid JSON for rule config: {err}") from err

    images = file_to_images(file_name, file_bytes)

    try:
        invoice, confidence, attempt_count = run_structured_extraction(
            images=images,
            provider=provider,
            model_name=model_name,
            api_key=api_key,
            min_confidence=min_confidence,
            max_attempts=2,
        )
    except ExtractionError as err:
        raise HTTPException(status_code=422, detail=f"Extraction failed: {err}") from err

    try:
        audit = audit_invoice(
            invoice,
            hsn_tax_rates=hsn_tax_rates,
            standard_rate_card=standard_rate_card,
        )

        conn = request.app.state.conn
        invoice_id = save_sqlite(conn, file_name, invoice, audit)
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Processing failed: {err}") from err

    return {
        "invoice_id": invoice_id,
        "vendor_name": invoice.vendor_name,
        "invoice_number": invoice.invoice_number,
        "invoice_date": invoice.invoice_date.isoformat(),
        "currency": invoice.currency,
        "extraction_confidence": confidence,
        "attempt_count": attempt_count,
        "billed_amount": audit.billed_amount,
        "audited_amount": audit.audited_amount,
        "recovery_potential": audit.recovery_potential,
        "vendor_type": audit.vendor_type,
        "flag_count": len(audit.flags),
        "flags": [
            {
                "flag_type": f.flag_type,
                "severity": f.severity,
                "message": f.message,
                "confidence": round(f.confidence, 3),
                "line_index": f.line_index,
                "amount_impact": round(f.amount_impact, 2),
            }
            for f in audit.flags
        ],
        "line_breakdown": audit.line_breakdown,
    }


@app.get(f"{settings.api_prefix}/dashboard")
def dashboard_summary(request: Request) -> dict[str, Any]:
    conn = request.app.state.conn
    return fetch_dashboard_summary(conn)


@app.get(f"{settings.api_prefix}/invoices")
def invoices(request: Request, limit: int = 50) -> list[dict[str, Any]]:
    conn = request.app.state.conn
    return fetch_recent_invoices(conn, limit=min(max(limit, 1), 200))


@app.post(f"{settings.api_prefix}/ingest/public")
def ingest_public_source(request: Request, source_name: str = Form(...), source_url: str = Form(...)) -> dict[str, Any]:
    try:
        records = fetch_public_records(source_url)
    except PublicDataIngestionError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err

    conn = request.app.state.conn
    run_id = save_ingestion_run(conn, source_name=source_name, source_url=source_url, records=records)

    return {
        "run_id": run_id,
        "source_name": source_name,
        "source_url": source_url,
        "record_count": len(records),
        "sample": records[:3],
    }


@app.get(f"{settings.api_prefix}/ingest/runs")
def ingestion_runs(request: Request, limit: int = 20) -> list[dict[str, Any]]:
    conn = request.app.state.conn
    return fetch_ingestion_runs(conn, limit=min(max(limit, 1), 200))
