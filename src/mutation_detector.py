"""Hijacked Genuine Job Listing Detector for RecruitGuard AI."""

from __future__ import annotations

import difflib
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detectors import STANDARD_PERSONAL_EMAIL_DOMAINS, evaluate_rules
from src.preprocessing import TEXT_COLUMNS, build_combined_series, combine_job_fields, combine_raw_text
from src.risk_engine import ARTIFACTS_DIR, VECTORIZER_PATH, analyze_job_posting, load_artifacts
from src.train_model import DATA_PATH, load_dataset

REFERENCE_INDEX_PATH = ARTIFACTS_DIR / "genuine_reference_index.joblib"

_EMAIL_RE = re.compile(r"\b([a-zA-Z0-9._%+\-]+)@([a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})\b")
_URL_RE = re.compile(r"(?:https?://[^\s,;)\"']+|www\.[^\s,;)\"']+|#URL_[a-zA-Z0-9]+#)", re.IGNORECASE)
_MESSAGING_RE = re.compile(
    r"\b(?:whats\s*app|wa\.me/\d+|telegram|t\.me/[a-zA-Z0-9_]+|signal\s+app)\b",
    re.IGNORECASE,
)
_EMAIL_PLACEHOLDER_RE = re.compile(r"#EMAIL_[a-zA-Z0-9]+#", re.IGNORECASE)

_CACHED_INDEX: Optional[Dict[str, Any]] = None

HIGH_SIMILARITY_THRESHOLD = 65.0  # Must be strictly above 65%


def _extract_contact_signals(text: str) -> Dict[str, List[str]]:
    """Extract emails, personal emails, URLs/placeholders, and messaging contacts."""
    emails = sorted({f"{u.lower()}@{d.lower()}" for u, d in _EMAIL_RE.findall(text or "")})
    personal_emails = sorted(
        e for e in emails if e.rsplit("@", 1)[-1] in STANDARD_PERSONAL_EMAIL_DOMAINS
    )
    official_emails = sorted(
        e for e in emails if e.rsplit("@", 1)[-1] not in STANDARD_PERSONAL_EMAIL_DOMAINS
    )
    email_placeholders = sorted(set(_EMAIL_PLACEHOLDER_RE.findall(text or "")))
    urls = sorted(set(_URL_RE.findall(text or "")))
    messaging = sorted({m.lower() for m in _MESSAGING_RE.findall(text or "")})
    return {
        "emails": emails,
        "personal_emails": personal_emails,
        "official_emails": official_emails,
        "email_placeholders": email_placeholders,
        "urls": urls,
        "messaging": messaging,
    }


def _row_to_raw_text(row: Dict[str, Any]) -> str:
    return "\n".join(
        str(row.get(col, "") or "").strip()
        for col in TEXT_COLUMNS
        if str(row.get(col, "") or "").strip()
    )


def build_genuine_reference_index(
    data_path: Path = DATA_PATH,
    save_path: Path = REFERENCE_INDEX_PATH,
) -> Dict[str, Any]:
    """Build a TF-IDF reference index from GENUINE postings in the 80% training split ONLY."""
    _, vectorizer = load_artifacts()
    df, dataset_source, used_path = load_dataset(data_path)

    for col in TEXT_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df.dropna(subset=["fraudulent"]).copy()
    y = df["fraudulent"].astype(int)

    # Match the EXACT stratified 80:20 split used in src/train_model.py
    train_idx, _ = train_test_split(
        df.index,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    train_df = df.loc[train_idx]
    genuine_train_df = train_df[train_df["fraudulent"].astype(int) == 0].copy().reset_index(drop=True)

    cleaned_texts = build_combined_series(genuine_train_df)
    tfidf_matrix = vectorizer.transform(cleaned_texts)

    records: List[Dict[str, Any]] = []
    for idx, row in genuine_train_df.iterrows():
        rec: Dict[str, Any] = {
            "ref_id": int(idx),
            "job_id": int(row["job_id"]) if "job_id" in genuine_train_df.columns and pd.notna(row["job_id"]) else int(idx),
        }
        for col in TEXT_COLUMNS:
            rec[col] = "" if pd.isna(row[col]) else str(row[col])
        records.append(rec)

    index_obj = {
        "dataset_source": dataset_source,
        "dataset_path": used_path,
        "count": len(records),
        "matrix": tfidf_matrix,
        "records": records,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(index_obj, save_path, compress=3)
    print(
        f"Built genuine training reference index: {len(records)} legitimate postings "
        f"from {dataset_source} -> {save_path}"
    )
    return index_obj


def load_reference_index(force_reload: bool = False) -> Dict[str, Any]:
    """Load the cached genuine training reference index, building it if missing."""
    global _CACHED_INDEX
    if force_reload or _CACHED_INDEX is None:
        if not REFERENCE_INDEX_PATH.exists():
            _CACHED_INDEX = build_genuine_reference_index()
        else:
            _CACHED_INDEX = joblib.load(REFERENCE_INDEX_PATH)
    return _CACHED_INDEX


def _normalize_input(job_posting: Union[Dict[str, Any], str]) -> Tuple[str, str, str, str]:
    if isinstance(job_posting, str):
        return combine_job_fields(description=job_posting), job_posting, "", ""
    cleaned = combine_job_fields(
        title=str(job_posting.get("title", "") or ""),
        company_profile=str(job_posting.get("company_profile", "") or ""),
        description=str(job_posting.get("description", "") or ""),
        requirements=str(job_posting.get("requirements", "") or ""),
        benefits=str(job_posting.get("benefits", "") or ""),
    )
    raw = combine_raw_text(job_posting)
    contact_email = str(job_posting.get("contact_email", "") or "")
    salary_range = str(job_posting.get("salary_range", "") or "")
    return cleaned, raw, contact_email, salary_range


def _compute_text_diff_lines(ref_text: str, sub_text: str, max_lines: int = 40) -> List[Dict[str, str]]:
    """Compute a concise sentence/line-level diff showing removed and added lines."""
    ref_lines = [ln.strip() for ln in re.split(r"(?:\n+|(?<=[.!?])\s+)", ref_text) if ln.strip()]
    sub_lines = [ln.strip() for ln in re.split(r"(?:\n+|(?<=[.!?])\s+)", sub_text) if ln.strip()]
    raw_diff = list(
        difflib.unified_diff(
            ref_lines,
            sub_lines,
            fromfile="Genuine Reference",
            tofile="Submitted Listing",
            n=0,
            lineterm="",
        )
    )
    entries: List[Dict[str, str]] = []
    for line in raw_diff:
        if line.startswith(("---", "+++", "@@")):
            continue
        if line.startswith("+"):
            entries.append({"type": "added", "text": line[1:].strip()})
        elif line.startswith("-"):
            entries.append({"type": "removed", "text": line[1:].strip()})
        if len(entries) >= max_lines:
            break
    return entries


def detect_hijacked_listing(
    job_posting: Union[Dict[str, Any], str],
    reference_index: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare a submitted job posting against genuine training postings for hijacking mutations.

    Triggers a hijacked-listing alert ONLY when:
      - Cosine similarity > 65%, AND
      - At least one high-risk modification is detected.
    High similarity alone is NEVER flagged as fraud.
    """
    _, vectorizer = load_artifacts()
    index = reference_index if reference_index is not None else load_reference_index()

    cleaned_sub, raw_sub, contact_email, salary_range = _normalize_input(job_posting)
    sub_vec = vectorizer.transform([cleaned_sub])

    sims = cosine_similarity(sub_vec, index["matrix"]).ravel()
    best_idx = int(np.argmax(sims))
    best_sim_pct = round(float(sims[best_idx]) * 100.0, 2)
    ref_record = index["records"][best_idx]
    ref_raw = _row_to_raw_text(ref_record)

    ref_contacts = _extract_contact_signals(ref_raw)
    sub_contacts = _extract_contact_signals(f"{raw_sub}\n{contact_email}")

    ref_rules = evaluate_rules(ref_raw)
    sub_rules = evaluate_rules(raw_sub, contact_email=contact_email, salary_range=salary_range)
    ref_rule_map = {r["rule_id"]: r for r in ref_rules["triggered_rules"]}
    sub_rule_map = {r["rule_id"]: r for r in sub_rules["triggered_rules"]}

    high_risk_modifications: List[Dict[str, Any]] = []

    # 1. Official email / email reference replaced by personal/free email
    new_personal = sorted(set(sub_contacts["personal_emails"]) - set(ref_contacts["personal_emails"]))
    had_official_or_placeholder = bool(
        ref_contacts["official_emails"] or ref_contacts["email_placeholders"]
    )
    removed_official = sorted(set(ref_contacts["official_emails"]) - set(sub_contacts["official_emails"]))
    if new_personal and (
        had_official_or_placeholder or len(ref_contacts["personal_emails"]) == 0
    ):
        replaced_detail = (
            f"Official email(s) {removed_official or ref_contacts['email_placeholders']} "
            f"changed to personal email(s) {new_personal}."
            if had_official_or_placeholder
            else f"Personal/free email contact {new_personal} introduced where the genuine reference had none."
        )
        high_risk_modifications.append(
            {
                "mod_type": "EMAIL_REPLACED_WITH_PERSONAL",
                "label": "Official Email Replaced by Personal/Free Email",
                "severity": "high",
                "reference_evidence": (
                    ", ".join(ref_contacts["official_emails"] or ref_contacts["email_placeholders"])
                    or "None"
                ),
                "submitted_evidence": ", ".join(new_personal),
                "explanation": replaced_detail,
            }
        )

    # 2. Payment or registration fee introduced
    for rule_id, label in (
        ("FEE_REQUEST", "Registration / Application Fee Introduced"),
        ("SECURITY_DEPOSIT", "Security Deposit Introduced"),
    ):
        if rule_id in sub_rule_map and rule_id not in ref_rule_map:
            high_risk_modifications.append(
                {
                    "mod_type": rule_id,
                    "label": label,
                    "severity": "critical",
                    "reference_evidence": "No fee/deposit requirement in reference",
                    "submitted_evidence": sub_rule_map[rule_id]["matched_text"],
                    "explanation": sub_rule_map[rule_id]["explanation"],
                }
            )

    # 3. Official website replaced by messaging-app contact (or messaging contact introduced)
    new_messaging = sorted(set(sub_contacts["messaging"]) - set(ref_contacts["messaging"]))
    if new_messaging or ("MESSAGING_REDIRECT" in sub_rule_map and "MESSAGING_REDIRECT" not in ref_rule_map):
        had_website = bool(ref_contacts["urls"])
        sub_ev = (
            sub_rule_map["MESSAGING_REDIRECT"]["matched_text"]
            if "MESSAGING_REDIRECT" in sub_rule_map
            else ", ".join(new_messaging)
        )
        high_risk_modifications.append(
            {
                "mod_type": "WEBSITE_REPLACED_WITH_MESSAGING",
                "label": (
                    "Official Website Replaced by Messaging App"
                    if had_website and not sub_contacts["urls"]
                    else "Messaging-App Contact Redirect Added"
                ),
                "severity": "high",
                "reference_evidence": ", ".join(ref_contacts["urls"][:3]) if had_website else "No messaging redirect in reference",
                "submitted_evidence": sub_ev,
                "explanation": (
                    "Added WhatsApp/Telegram contact instructions not present in the genuine reference posting."
                ),
            }
        )

    # 4. Suspicious payment instructions / banking info added
    for rule_id, label in (
        ("PAYMENT_WIRE_TRANSFER", "Suspicious Payment / Wire Instructions Added"),
        ("BANKING_INFO_REQUEST", "Sensitive Banking Info Request Added"),
        ("SUSPICIOUS_EMAIL_DOMAIN", "Suspicious Email Domain Introduced"),
    ):
        if rule_id in sub_rule_map and rule_id not in ref_rule_map:
            high_risk_modifications.append(
                {
                    "mod_type": rule_id,
                    "label": label,
                    "severity": "critical" if rule_id != "SUSPICIOUS_EMAIL_DOMAIN" else "high",
                    "reference_evidence": "Not present in genuine reference",
                    "submitted_evidence": sub_rule_map[rule_id]["matched_text"],
                    "explanation": sub_rule_map[rule_id]["explanation"],
                }
            )

    similarity_triggered = best_sim_pct > HIGH_SIMILARITY_THRESHOLD
    alert_triggered = similarity_triggered and len(high_risk_modifications) > 0

    if alert_triggered:
        alert_status = "HIJACKED LISTING ALERT"
        explanation = (
            f"Submitted listing is {best_sim_pct:.1f}% similar (> 65%) to genuine training "
            f"posting #{ref_record['job_id']} ('{ref_record['title']}') AND contains "
            f"{len(high_risk_modifications)} high-risk modification(s)."
        )
    elif similarity_triggered:
        alert_status = "Close Match — No Hijacking Detected"
        explanation = (
            f"Submitted listing is {best_sim_pct:.1f}% similar to genuine training posting "
            f"#{ref_record['job_id']} ('{ref_record['title']}'), with NO high-risk modifications. "
            "High similarity alone is NOT flagged as fraud."
        )
    else:
        alert_status = "No Close Genuine Match"
        explanation = (
            f"Highest similarity to any genuine training posting is {best_sim_pct:.1f}% "
            f"(≤ 65% threshold). Closest reference: #{ref_record['job_id']} ('{ref_record['title']}')."
        )

    diff_lines = _compute_text_diff_lines(ref_raw, raw_sub)
    submitted_analysis = analyze_job_posting(job_posting)

    return {
        "alert_triggered": alert_triggered,
        "alert_status": alert_status,
        "similarity_pct": best_sim_pct,
        "similarity_threshold": HIGH_SIMILARITY_THRESHOLD,
        "closest_reference": ref_record,
        "closest_reference_raw": ref_raw,
        "reference_contacts": ref_contacts,
        "submitted_contacts": sub_contacts,
        "high_risk_modifications": high_risk_modifications,
        "diff_lines": diff_lines,
        "submitted_analysis": submitted_analysis,
        "explanation": explanation,
    }


def get_hijack_demo_samples(reference_index: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """Build live demo postings directly from a real genuine training posting (zero fabricated results)."""
    index = reference_index if reference_index is not None else load_reference_index()
    # Choose a crisp, readable genuine posting with decent description length
    chosen = index["records"][0]
    for rec in index["records"][:250]:
        if len(rec["description"]) >= 250 and len(rec["company_profile"]) >= 80 and rec["title"]:
            chosen = rec
            break

    clean_copy = {col: chosen[col] for col in TEXT_COLUMNS}
    clean_copy["contact_email"] = ""
    clean_copy["salary_range"] = ""

    hijacked_copy = dict(clean_copy)
    hijacked_copy["description"] = (
        f"{clean_copy['description']}\n\n"
        "URGENT UPDATE: Do not apply on the company portal. Contact our recruiter on WhatsApp "
        "immediately and send a refundable registration fee of $60 via wire transfer to reserve "
        "your interview slot. Send your resume to fast.hire.onboarding@gmail.com."
    )
    hijacked_copy["contact_email"] = "fast.hire.onboarding@gmail.com"
    hijacked_copy["salary_range"] = ""

    return {
        "Hijacked Genuine Listing (Tampered Copy)": hijacked_copy,
        "Unmodified Genuine Listing (High Similarity, Safe)": clean_copy,
    }
