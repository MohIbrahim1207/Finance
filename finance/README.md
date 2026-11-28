# Vendor Leakage Intelligence

Production-oriented invoice discrepancy intelligence system for AP teams.

## What is implemented now

- Existing Streamlit app remains available in `app.py`.
- New FastAPI backend in `api/main.py`.
- Service modules:
  - `services/extraction_service.py` for OCR/model extraction orchestration.
  - `services/persistence_service.py` for SQLite persistence and dashboard aggregates.
  - `services/public_data_ingestion.py` for ingesting real public JSON sources with provenance capture.
- Lightweight dashboard page at `/`.
- Deployment scaffolding: `Dockerfile`, `render.yaml`, `.env.example`.

## API endpoints

- `GET /health`
- `POST /api/process` (multipart file upload + provider/model params)
- `GET /api/dashboard`
- `GET /api/invoices?limit=50`
- `POST /api/ingest/public` (source_name + source_url)
- `GET /api/ingest/runs`

## Local run

1. Create and activate virtual environment (already present in this workspace as `.venv`).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Set environment values from `.env.example`.
4. Run API:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

5. Open `http://localhost:8000`.

## Render deploy

1. Push repository to GitHub.
2. In Render, create a new Blueprint deployment and point to repo.
3. Render will use `render.yaml` and `Dockerfile`.
4. Add secrets in Render dashboard:
   - `OPENAI_API_KEY`
   - `ANTHROPIC_API_KEY` (optional if using OpenAI only)
5. Verify `GET /health` on the live URL.

## Notes

- Current persistence is SQLite (`DB_PATH`, default `vendor_leakage.db`).
- Next implementation step is migrating storage to managed Postgres and adding contract/rate-card entities for stronger legitimate-variance classification.
