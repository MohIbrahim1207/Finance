from __future__ import annotations

from datetime import datetime
from typing import Any

import requests


class PublicDataIngestionError(Exception):
    pass


def fetch_public_records(source_url: str, timeout: int = 25) -> list[dict[str, Any]]:
    try:
        response = requests.get(source_url, timeout=timeout)
        response.raise_for_status()
    except requests.RequestException as err:
        raise PublicDataIngestionError(f"Failed to fetch source URL: {err}") from err

    payload = response.json()
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        if isinstance(payload.get("records"), list):
            records = payload["records"]
        elif isinstance(payload.get("data"), list):
            records = payload["data"]
        else:
            records = [payload]
    else:
        records = []

    normalized: list[dict[str, Any]] = []
    fetched_at = datetime.utcnow().isoformat()
    for idx, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        normalized.append(
            {
                "record_index": idx,
                "source_url": source_url,
                "fetched_at": fetched_at,
                "record": record,
            }
        )
    return normalized
