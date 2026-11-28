from __future__ import annotations

import sqlite3
import json
from datetime import datetime
from typing import Any

import pandas as pd

from config import settings
from logic_engine import InvoiceExtraction, get_dashboard_stats, get_flags_by_type, get_recovery_by_vendor


def init_sqlite(db_path: str | None = None) -> sqlite3.Connection:
    path = db_path or settings.db_path
    conn = sqlite3.connect(path, check_same_thread=False)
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
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ingestion_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_name TEXT,
            source_url TEXT,
            record_count INTEGER,
            fetched_at TEXT,
            sample_payload TEXT
        )
        """
    )
    conn.commit()
    return conn


def save_sqlite(conn: sqlite3.Connection, source_file: str, invoice: InvoiceExtraction, audit: Any) -> int:
    now = datetime.utcnow().isoformat()
    cursor = conn.cursor()
    cursor.execute(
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
    invoice_id = cursor.lastrowid

    for idx, item in enumerate(invoice.line_items):
        audited_line_total = None
        if idx < len(audit.line_breakdown):
            audited_line_total = audit.line_breakdown[idx]["line_total_audited"]

        cursor.execute(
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
        cursor.execute(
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


def fetch_recent_invoices(conn: sqlite3.Connection, limit: int = 50) -> list[dict[str, Any]]:
    cursor = conn.execute(
        """
        SELECT id, source_file, vendor_name, invoice_number, invoice_date, total_printed,
               billed_amount, audited_amount, recovery_potential, extraction_confidence, created_at
        FROM invoices
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )
    columns = [d[0] for d in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def fetch_dashboard_summary(conn: sqlite3.Connection) -> dict[str, Any]:
    stats = get_dashboard_stats(conn)
    by_vendor_df = get_recovery_by_vendor(conn).head(10)
    by_flag_df = get_flags_by_type(conn).head(10)

    by_vendor: list[dict[str, Any]] = by_vendor_df.to_dict(orient="records") if not by_vendor_df.empty else []
    by_flag: list[dict[str, Any]] = by_flag_df.to_dict(orient="records") if not by_flag_df.empty else []

    return {
        "stats": stats,
        "recovery_by_vendor": by_vendor,
        "flags_by_type": by_flag,
    }


def fetch_line_items_for_vendor(conn: sqlite3.Connection, vendor_name: str) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT i.vendor_name, i.invoice_date, l.description, l.quantity, l.unit_rate, l.uom
        FROM line_items l
        JOIN invoices i ON i.id = l.invoice_id
        WHERE LOWER(TRIM(i.vendor_name)) = LOWER(TRIM(?))
        """,
        conn,
        params=(vendor_name,),
    )


def save_ingestion_run(
    conn: sqlite3.Connection,
    source_name: str,
    source_url: str,
    records: list[dict[str, Any]],
) -> int:
    fetched_at = datetime.utcnow().isoformat()
    sample_payload = json.dumps(records[:3], ensure_ascii=True)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO ingestion_runs (source_name, source_url, record_count, fetched_at, sample_payload)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            source_name,
            source_url,
            len(records),
            fetched_at,
            sample_payload,
        ),
    )
    conn.commit()
    return int(cursor.lastrowid)


def fetch_ingestion_runs(conn: sqlite3.Connection, limit: int = 20) -> list[dict[str, Any]]:
    cursor = conn.execute(
        """
        SELECT id, source_name, source_url, record_count, fetched_at, sample_payload
        FROM ingestion_runs
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )
    columns = [d[0] for d in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]
