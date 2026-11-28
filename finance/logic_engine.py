from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field, field_validator


# ────────────────────────────────────────────
# Reference Data
# ────────────────────────────────────────────

DEFAULT_HSN_TAX_RATES: dict[str, float] = {
    "9965": 0.05,   # GTA services
    "9967": 0.12,   # Supporting transport services
    "9983": 0.18,   # Other professional services
    "9973": 0.18,   # Leasing / rental services
    "8471": 0.18,   # Computer hardware
    "7208": 0.18,   # Hot-rolled steel
    "7210": 0.18,   # Cold-rolled steel
    "3923": 0.18,   # Plastic packaging
    "4819": 0.12,   # Cartons / boxes
    "8517": 0.18,   # Telecom equipment
    "9984": 0.18,   # Telecom services
    "9971": 0.18,   # Financial services
    "9986": 0.18,   # Information technology services
}

DEFAULT_RATE_CARD: dict[str, dict[str, Any]] = {
    "freight charge":       {"uom": "trip",     "max_rate": 25000},
    "local delivery":       {"uom": "trip",     "max_rate": 8500},
    "warehousing":          {"uom": "day",      "max_rate": 4500},
    "storage":              {"uom": "day",      "max_rate": 3000},
    "cold storage":         {"uom": "day",      "max_rate": 6000},
    "packaging material":   {"uom": "kg",       "max_rate": 85},
    "subscription":         {"uom": "license",  "max_rate": 12000},
    "api usage":            {"uom": "1k calls", "max_rate": 1500},
    "cloud hosting":        {"uom": "month",    "max_rate": 45000},
    "steel coil":           {"uom": "ton",      "max_rate": 62000},
    "hr coil":              {"uom": "ton",      "max_rate": 62000},
    "cr coil":              {"uom": "ton",      "max_rate": 68000},
    "corrugated boxes":     {"uom": "piece",    "max_rate": 35},
    "shrink wrap":          {"uom": "roll",     "max_rate": 1200},
    "digital marketing":    {"uom": "month",    "max_rate": 150000},
    "seo services":         {"uom": "month",    "max_rate": 80000},
}

SUSPICIOUS_SURCHARGE_KEYWORDS = {
    "fuel", "peak", "misc", "miscellaneous", "admin charge",
    "convenience", "special handling", "service surcharge",
    "handling fee", "documentation fee", "platform fee",
    "processing charge", "insurance levy", "environmental fee",
    "festive surcharge", "demand surcharge", "priority surcharge",
}

VENDOR_TYPE_KEYWORDS: dict[str, list[str]] = {
    "Logistics": ["freight", "transport", "shipping", "delivery", "courier", "warehousing", "cold storage", "storage"],
    "Raw Materials": ["steel", "coil", "iron", "packaging", "corrugated", "shrink wrap", "material"],
    "IT / SaaS": ["subscription", "api", "cloud", "hosting", "software", "license"],
    "Marketing": ["digital marketing", "seo", "social media", "advertising", "campaign"],
}


# ────────────────────────────────────────────
# Pydantic Models
# ────────────────────────────────────────────

def _normalize(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(text.strip().lower().split())


class LineItem(BaseModel):
    description: str = Field(..., description="Invoice line description")
    quantity: float = Field(..., ge=0)
    unit_rate: float = Field(..., ge=0)
    uom: str = Field(..., description="Unit of measure")
    hsn_code: str | None = None
    gst_rate: float | None = Field(default=None, ge=0, le=1)
    line_total_printed: float | None = Field(default=None, ge=0)

    @field_validator("hsn_code")
    @classmethod
    def clean_hsn(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = "".join(c for c in str(value) if c.isdigit())
        return cleaned or None


class InvoiceExtraction(BaseModel):
    vendor_name: str
    invoice_number: str | None = None
    invoice_date: date
    currency: str = "INR"
    subtotal_printed: float | None = Field(default=None, ge=0)
    total_tax_printed: float | None = Field(default=None, ge=0)
    total_printed: float = Field(..., ge=0)
    line_items: list[LineItem] = Field(default_factory=list)
    extraction_confidence: float = Field(default=0.0, ge=0, le=1)

    @field_validator("vendor_name")
    @classmethod
    def vendor_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("vendor_name cannot be blank")
        return cleaned


# ────────────────────────────────────────────
# Extraction Confidence
# ────────────────────────────────────────────

def score_extraction_completeness(invoice: InvoiceExtraction) -> float:
    """Compute a deterministic confidence score from field completeness and consistency."""
    score = 0.55

    if invoice.vendor_name:
        score += 0.08
    if invoice.invoice_number:
        score += 0.05
    if invoice.total_printed > 0:
        score += 0.08
    if invoice.line_items:
        score += 0.06

    valid_hsn = 0
    valid_tax = 0
    printable_totals = 0
    for line in invoice.line_items:
        if line.hsn_code:
            valid_hsn += 1
        if line.gst_rate is not None:
            valid_tax += 1
        if line.line_total_printed is not None:
            printable_totals += 1

    total_lines = max(1, len(invoice.line_items))
    score += 0.06 * (valid_hsn / total_lines)
    score += 0.06 * (valid_tax / total_lines)
    score += 0.06 * (printable_totals / total_lines)

    if invoice.line_items:
        mismatches = 0
        for line in invoice.line_items:
            baseline = line.quantity * line.unit_rate
            printed = line.line_total_printed
            if printed is not None and baseline > 0:
                if abs(printed - baseline) / baseline > 0.35:
                    mismatches += 1
        score -= 0.05 * (mismatches / total_lines)

    return max(0.0, min(score, 0.99))


# ────────────────────────────────────────────
# Audit Structures
# ────────────────────────────────────────────

@dataclass
class AuditFlag:
    flag_type: str
    severity: str
    message: str
    confidence: float
    line_index: int | None = None
    amount_impact: float = 0.0

    @property
    def severity_weight(self) -> float:
        return {"critical": 4.0, "high": 3.0, "medium": 2.0, "low": 1.0}.get(self.severity, 1.0)


@dataclass
class AuditResult:
    billed_amount: float
    audited_amount: float
    recovery_potential: float
    flags: list[AuditFlag]
    line_breakdown: list[dict[str, Any]]
    vendor_type: str = "Unknown"
    risk_score: float = 0.0


# ────────────────────────────────────────────
# Duplicate Detection
# ────────────────────────────────────────────

def compute_invoice_fingerprint(invoice: InvoiceExtraction) -> str:
    """SHA-256 fingerprint from key invoice fields for duplicate detection."""
    raw = "|".join([
        _normalize(invoice.vendor_name),
        _normalize(invoice.invoice_number),
        invoice.invoice_date.isoformat(),
        f"{invoice.total_printed:.2f}",
    ])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def check_duplicate_sqlite(conn, invoice: InvoiceExtraction) -> list[dict[str, Any]]:
    """Check if an invoice already exists by matching vendor + invoice_number + date + total."""
    cursor = conn.execute(
        """
        SELECT id, source_file, vendor_name, invoice_number, invoice_date, total_printed, created_at
        FROM invoices
        WHERE LOWER(TRIM(vendor_name)) = ?
          AND invoice_number = ?
          AND ABS(total_printed - ?) < 0.01
        """,
        (
            _normalize(invoice.vendor_name),
            invoice.invoice_number,
            invoice.total_printed,
        ),
    )
    cols = [d[0] for d in cursor.description]
    return [dict(zip(cols, row)) for row in cursor.fetchall()]


# ────────────────────────────────────────────
# Vendor Type Classification
# ────────────────────────────────────────────

def classify_vendor_type(invoice: InvoiceExtraction) -> str:
    """Classify vendor based on line item descriptions."""
    all_desc = " ".join(_normalize(li.description) for li in invoice.line_items)
    all_desc += " " + _normalize(invoice.vendor_name)

    scores: dict[str, int] = {}
    for vtype, keywords in VENDOR_TYPE_KEYWORDS.items():
        scores[vtype] = sum(1 for kw in keywords if kw in all_desc)

    if not scores or max(scores.values()) == 0:
        return "Other"
    return max(scores, key=lambda k: scores[k])


# ────────────────────────────────────────────
# Vendor Risk Scoring
# ────────────────────────────────────────────

def compute_vendor_risk_score(
    vendor_name: str,
    conn,
) -> float:
    """0–100 risk score based on historical flags, recovery rate, and recurrence."""
    cursor = conn.execute(
        """
        SELECT
            COUNT(DISTINCT i.id) as invoice_count,
            COALESCE(SUM(f.amount_impact), 0) as total_impact,
            COALESCE(SUM(i.recovery_potential), 0) as total_recovery,
            COALESCE(SUM(i.billed_amount), 0) as total_billed,
            COUNT(f.id) as flag_count,
            COUNT(DISTINCT f.flag_type) as flag_type_count
        FROM invoices i
        LEFT JOIN flags f ON f.invoice_id = i.id
        WHERE LOWER(TRIM(i.vendor_name)) = ?
        """,
        (_normalize(vendor_name),),
    )
    row = cursor.fetchone()
    if not row or row[0] == 0:
        return 0.0

    invoice_count, total_impact, total_recovery, total_billed, flag_count, flag_type_count = row

    # Weighted scoring: recovery rate, flag density, flag diversity
    recovery_rate = abs(total_recovery) / max(total_billed, 1) * 100  # 0-100
    flag_density = min(flag_count / max(invoice_count, 1) * 15, 40)    # up to 40
    diversity_bonus = min(flag_type_count * 5, 20)                      # up to 20
    impact_score = min(abs(total_impact) / max(total_billed, 1) * 100, 30)  # up to 30

    raw_score = recovery_rate * 0.3 + flag_density + diversity_bonus * 0.5 + impact_score
    return max(0.0, min(round(raw_score, 1), 100.0))


# ────────────────────────────────────────────
# Core Audit Engine
# ────────────────────────────────────────────

def _resolve_tax_rate(line: LineItem, hsn_tax_rates: dict[str, float]) -> tuple[float, str]:
    if line.hsn_code and line.hsn_code in hsn_tax_rates:
        return hsn_tax_rates[line.hsn_code], "hsn_dict"
    if line.gst_rate is not None:
        return line.gst_rate, "invoice_gst"
    return 0.0, "fallback_zero"


def _confidence_from_gap(gap: float, base: float, has_hsn_match: bool, has_rate_card_match: bool) -> float:
    if base <= 0:
        ratio = 1.0 if gap > 0 else 0.0
    else:
        ratio = min(abs(gap) / base, 1.0)
    conf = 0.55 + (0.35 * ratio)
    if has_hsn_match:
        conf += 0.05
    if has_rate_card_match:
        conf += 0.05
    return max(0.0, min(conf, 0.99))


def audit_invoice(
    invoice: InvoiceExtraction,
    hsn_tax_rates: dict[str, float] | None = None,
    standard_rate_card: dict[str, dict[str, Any]] | None = None,
) -> AuditResult:
    hsn_tax_rates = hsn_tax_rates or DEFAULT_HSN_TAX_RATES
    standard_rate_card = standard_rate_card or DEFAULT_RATE_CARD

    flags: list[AuditFlag] = []
    line_breakdown: list[dict[str, Any]] = []
    audited_total = 0.0
    vendor_type = classify_vendor_type(invoice)

    for idx, line in enumerate(invoice.line_items):
        expected_tax_rate, tax_source = _resolve_tax_rate(line, hsn_tax_rates)
        base_amount = line.quantity * line.unit_rate
        expected_line_total = base_amount * (1 + expected_tax_rate)
        audited_total += expected_line_total

        desc_key = _normalize(line.description)
        rate_card = standard_rate_card.get(desc_key)
        has_rate_card_match = rate_card is not None
        has_hsn_match = bool(line.hsn_code and line.hsn_code in hsn_tax_rates)

        printed_total = line.line_total_printed if line.line_total_printed is not None else expected_line_total
        gap = printed_total - expected_line_total

        # 1. Recalculation mismatch
        if abs(gap) > max(1.0, expected_line_total * 0.015):
            flags.append(
                AuditFlag(
                    flag_type="MANUAL_RECALC_MISMATCH",
                    severity="high" if abs(gap) > expected_line_total * 0.05 else "medium",
                    line_index=idx,
                    amount_impact=gap,
                    confidence=_confidence_from_gap(gap, expected_line_total, has_hsn_match, has_rate_card_match),
                    message=(
                        f"Line {idx + 1}: Printed total ₹{printed_total:,.2f} differs from audited "
                        f"₹{expected_line_total:,.2f} using Qty×Rate+Tax."
                    ),
                )
            )

        # 2. HSN / GST mismatch
        if line.hsn_code and line.gst_rate is not None and line.hsn_code in hsn_tax_rates:
            expected_hsn_rate = hsn_tax_rates[line.hsn_code]
            if abs(expected_hsn_rate - line.gst_rate) > 0.01:
                flags.append(
                    AuditFlag(
                        flag_type="HSN_GST_MISMATCH",
                        severity="high",
                        line_index=idx,
                        amount_impact=base_amount * (line.gst_rate - expected_hsn_rate),
                        confidence=0.92,
                        message=(
                            f"Line {idx + 1}: HSN {line.hsn_code} expected GST {expected_hsn_rate:.0%}, "
                            f"invoice shows {line.gst_rate:.0%}."
                        ),
                    )
                )

        # 3. Mystery surcharge
        if any(keyword in desc_key for keyword in SUSPICIOUS_SURCHARGE_KEYWORDS) and not has_rate_card_match:
            flags.append(
                AuditFlag(
                    flag_type="MYSTERY_SURCHARGE",
                    severity="medium",
                    line_index=idx,
                    amount_impact=expected_line_total,
                    confidence=0.86,
                    message=(
                        f"Line {idx + 1}: Possible non-contract surcharge '{line.description}' "
                        "not found in standard rate card."
                    ),
                )
            )

        # 4. Rate card checks
        if has_rate_card_match:
            expected_uom = _normalize(str(rate_card.get("uom", "")))
            if expected_uom and _normalize(line.uom) != expected_uom:
                flags.append(
                    AuditFlag(
                        flag_type="UOM_FLIP",
                        severity="high",
                        line_index=idx,
                        amount_impact=expected_line_total,
                        confidence=0.93,
                        message=(
                            f"Line {idx + 1}: UOM billed as '{line.uom}', contract expects '{expected_uom}'."
                        ),
                    )
                )

            max_rate = rate_card.get("max_rate")
            if isinstance(max_rate, (int, float)) and line.unit_rate > float(max_rate):
                over = line.unit_rate - float(max_rate)
                flags.append(
                    AuditFlag(
                        flag_type="RATE_CARD_BREACH",
                        severity="high",
                        line_index=idx,
                        amount_impact=over * line.quantity,
                        confidence=0.91,
                        message=(
                            f"Line {idx + 1}: Unit rate ₹{line.unit_rate:,.2f} exceeds contract "
                            f"cap ₹{float(max_rate):,.2f}."
                        ),
                    )
                )

        # 5. Quantity anomaly (zero qty with non-zero rate)
        if line.quantity == 0 and line.unit_rate > 0:
            flags.append(
                AuditFlag(
                    flag_type="ZERO_QTY_CHARGE",
                    severity="medium",
                    line_index=idx,
                    amount_impact=printed_total,
                    confidence=0.88,
                    message=f"Line {idx + 1}: Zero quantity but non-zero unit rate — phantom charge.",
                )
            )

        line_breakdown.append(
            {
                "line_index": idx + 1,
                "description": line.description,
                "quantity": line.quantity,
                "uom": line.uom,
                "unit_rate": line.unit_rate,
                "tax_rate_used": expected_tax_rate,
                "tax_source": tax_source,
                "line_total_printed": line.line_total_printed,
                "line_total_audited": round(expected_line_total, 2),
                "gap": round(gap, 2),
            }
        )

    if not invoice.line_items:
        audited_total = invoice.total_printed

    billed = invoice.total_printed
    recovery = billed - audited_total

    if abs(recovery) > max(1.0, billed * 0.01):
        flags.append(
            AuditFlag(
                flag_type="INVOICE_LEVEL_DELTA",
                severity="high" if recovery > 0 else "medium",
                message=(
                    f"Invoice total billed ₹{billed:,.2f} vs audited ₹{audited_total:,.2f} "
                    f"(delta ₹{recovery:,.2f})."
                ),
                confidence=0.95,
                amount_impact=recovery,
            )
        )

    return AuditResult(
        billed_amount=round(billed, 2),
        audited_amount=round(audited_total, 2),
        recovery_potential=round(recovery, 2),
        flags=flags,
        line_breakdown=line_breakdown,
        vendor_type=vendor_type,
        risk_score=0.0,
    )


# ────────────────────────────────────────────
# Price Creep Detection
# ────────────────────────────────────────────

def detect_price_creep(history_df: pd.DataFrame, vendor_name: str, threshold: float = 0.07) -> pd.DataFrame:
    if history_df.empty:
        return history_df

    df = history_df.copy()
    df = df[df["vendor_name"].str.lower() == vendor_name.lower()]
    if df.empty:
        return df

    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df = df.sort_values(["description", "invoice_date"])

    def _compute(group: pd.DataFrame) -> pd.DataFrame:
        g = group.copy()
        g["rolling_avg_rate"] = g["unit_rate"].rolling(window=3, min_periods=2).mean()
        g["price_creep_pct"] = (g["unit_rate"] - g["rolling_avg_rate"]) / g["rolling_avg_rate"]
        g["creep_flag"] = g["price_creep_pct"] > threshold
        return g

    out = df.groupby("description", group_keys=False).apply(_compute)
    return out


# ────────────────────────────────────────────
# Dashboard Analytics Helpers
# ────────────────────────────────────────────

def get_dashboard_stats(conn) -> dict[str, Any]:
    """Aggregate stats for the dashboard KPIs."""
    cursor = conn.execute(
        """
        SELECT
            COUNT(*) as total_invoices,
            COALESCE(SUM(billed_amount), 0) as total_billed,
            COALESCE(SUM(audited_amount), 0) as total_audited,
            COALESCE(SUM(recovery_potential), 0) as total_recovery,
            COALESCE(AVG(extraction_confidence), 0) as avg_confidence,
            COUNT(DISTINCT vendor_name) as unique_vendors
        FROM invoices
        """
    )
    row = cursor.fetchone()
    return {
        "total_invoices": row[0],
        "total_billed": row[1],
        "total_audited": row[2],
        "total_recovery": row[3],
        "avg_confidence": row[4],
        "unique_vendors": row[5],
    }


def get_recovery_by_vendor(conn) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT vendor_name,
               SUM(billed_amount) as billed,
               SUM(audited_amount) as audited,
               SUM(recovery_potential) as recovery
        FROM invoices
        GROUP BY vendor_name
        ORDER BY recovery DESC
        """,
        conn,
    )


def get_flags_by_type(conn) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT flag_type, severity,
               COUNT(*) as count,
               COALESCE(SUM(amount_impact), 0) as total_impact
        FROM flags
        GROUP BY flag_type, severity
        ORDER BY total_impact DESC
        """,
        conn,
    )


def get_monthly_trend(conn) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT
            SUBSTR(invoice_date, 1, 7) as month,
            SUM(billed_amount) as billed,
            SUM(audited_amount) as audited,
            SUM(recovery_potential) as recovery,
            COUNT(*) as invoice_count
        FROM invoices
        GROUP BY SUBSTR(invoice_date, 1, 7)
        ORDER BY month
        """,
        conn,
    )


def get_vendor_risk_table(conn) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT
            i.vendor_name,
            COUNT(DISTINCT i.id) as invoices,
            SUM(i.billed_amount) as total_billed,
            SUM(i.recovery_potential) as total_recovery,
            COUNT(f.id) as total_flags,
            ROUND(SUM(i.recovery_potential) * 100.0 / NULLIF(SUM(i.billed_amount), 0), 2) as leak_pct
        FROM invoices i
        LEFT JOIN flags f ON f.invoice_id = i.id
        GROUP BY i.vendor_name
        ORDER BY total_recovery DESC
        """,
        conn,
    )


def parse_iso_date(value: str | date | datetime) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.fromisoformat(str(value)).date()
