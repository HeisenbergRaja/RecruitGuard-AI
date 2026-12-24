"""Text preprocessing helpers for RecruitGuard AI."""

from __future__ import annotations

import html
import re
from typing import Any, Dict

import pandas as pd

TEXT_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]

# Matches placeholder tokens in EMSCAD such as #URL_abc123#, #EMAIL_xyz#, #PHONE_123#
_EMSCAD_PLACEHOLDER_RE = re.compile(r"#(?:URL|EMAIL|PHONE)_[a-zA-Z0-9]+#", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_KEEP_SPACE_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def _safe_str(value: Any) -> str:
    """Convert a value to a clean string, turning NaN/None into empty text."""
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def combine_raw_text(job_posting: Dict[str, Any]) -> str:
    """Combine job posting fields while preserving emails, URLs, and symbols for rule checks."""
    parts = [_safe_str(job_posting.get(col, "")) for col in TEXT_COLUMNS]
    # Include optional extra fields for rule detection when supplied via UI
    for extra in ("contact_email", "salary_range"):
        val = _safe_str(job_posting.get(extra, ""))
        if val:
            parts.append(val)
    return "\n".join(part for part in parts if part)


def clean_text(text: Any) -> str:
    """Normalize text for TF-IDF vectorization."""
    raw = _safe_str(text)
    if not raw:
        return ""
    raw = html.unescape(raw)
    raw = _HTML_TAG_RE.sub(" ", raw)
    raw = _EMSCAD_PLACEHOLDER_RE.sub(" ", raw)
    raw = raw.lower()
    raw = _NON_ALPHA_KEEP_SPACE_RE.sub(" ", raw)
    raw = _WHITESPACE_RE.sub(" ", raw).strip()
    return raw


def combine_job_fields(
    title: str = "",
    company_profile: str = "",
    description: str = "",
    requirements: str = "",
    benefits: str = "",
) -> str:
    """Combine the five core job posting fields and clean them for ML inference."""
    joined = " ".join(
        part
        for part in (
            _safe_str(title),
            _safe_str(company_profile),
            _safe_str(description),
            _safe_str(requirements),
            _safe_str(benefits),
        )
        if part
    )
    return clean_text(joined)


def build_combined_series(df: pd.DataFrame) -> pd.Series:
    """Combine the five core text columns across a dataframe and apply cleaning."""
    working = pd.DataFrame(index=df.index)
    for col in TEXT_COLUMNS:
        if col in df.columns:
            working[col] = df[col].fillna("").astype(str)
        else:
            working[col] = ""
    raw_combined = working[TEXT_COLUMNS].agg(" ".join, axis=1)
    return raw_combined.apply(clean_text)
