"""Hybrid risk scoring engine and reusable prediction API for RecruitGuard AI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detectors import evaluate_rules
from src.preprocessing import clean_text, combine_job_fields, combine_raw_text

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "fraud_model.joblib"
VECTORIZER_PATH = ARTIFACTS_DIR / "tfidf_vectorizer.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

ML_WEIGHT = 0.70
RULE_WEIGHT = 0.30

_CACHED_MODEL = None
_CACHED_VECTORIZER = None


def load_artifacts(force_reload: bool = False) -> Tuple[Any, Any]:
    """Load the saved Logistic Regression model and TF-IDF vectorizer."""
    global _CACHED_MODEL, _CACHED_VECTORIZER
    if force_reload or _CACHED_MODEL is None or _CACHED_VECTORIZER is None:
        if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
            raise FileNotFoundError(
                "Trained model artifacts not found in 'artifacts/'. "
                "Please run `python src/train_model.py` first."
            )
        _CACHED_MODEL = joblib.load(MODEL_PATH)
        _CACHED_VECTORIZER = joblib.load(VECTORIZER_PATH)
    return _CACHED_MODEL, _CACHED_VECTORIZER


def load_metrics() -> Optional[Dict[str, Any]]:
    """Load saved evaluation metrics JSON if available."""
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def classify_risk_category(score: float) -> str:
    """Map a 0-100 risk score into RecruitGuard AI risk tiers."""
    rounded = int(round(max(0.0, min(100.0, score))))
    if rounded <= 34:
        return "Low"
    if rounded <= 59:
        return "Medium"
    if rounded <= 79:
        return "High"
    return "Critical"


def _normalize_posting(job_posting: Union[Dict[str, Any], str]) -> Tuple[str, str, str, str]:
    """Return (cleaned_ml_text, raw_text, contact_email, salary_range)."""
    if isinstance(job_posting, str):
        cleaned = clean_text(job_posting)
        return cleaned, job_posting, "", ""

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


def get_top_positive_tfidf_features(
    tfidf_vector,
    vectorizer,
    model,
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    """Return the top positive fraud-associated TF-IDF features active in a posting."""
    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_[0]

    row = tfidf_vector.tocoo()
    contributions: List[Dict[str, Any]] = []

    for col_idx, tfidf_val in zip(row.col, row.data):
        coef = float(coefs[col_idx])
        contribution = float(tfidf_val * coef)
        if contribution > 0:
            contributions.append(
                {
                    "feature": str(feature_names[col_idx]),
                    "tfidf_weight": round(float(tfidf_val), 4),
                    "model_coef": round(coef, 4),
                    "contribution": round(contribution, 4),
                }
            )

    contributions.sort(key=lambda item: item["contribution"], reverse=True)
    return contributions[:top_n]


def predict_job_fraud(job_posting: Union[Dict[str, Any], str]) -> float:
    """Reusable prediction function: accepts a job posting dict or text and returns fraud probability (0..1)."""
    model, vectorizer = load_artifacts()
    cleaned_text, _, _, _ = _normalize_posting(job_posting)
    vectorized = vectorizer.transform([cleaned_text])
    probability = float(model.predict_proba(vectorized)[0, 1])
    return round(probability, 4)


def analyze_job_posting(job_posting: Union[Dict[str, Any], str]) -> Dict[str, Any]:
    """Run full hybrid ML (70%) + rule-based (30%) fraud risk assessment with explainability."""
    model, vectorizer = load_artifacts()
    cleaned_text, raw_text, contact_email, salary_range = _normalize_posting(job_posting)

    vectorized = vectorizer.transform([cleaned_text])
    ml_probability = float(model.predict_proba(vectorized)[0, 1])
    ml_risk_score = round(ml_probability * 100.0, 2)

    rule_result = evaluate_rules(
        text=raw_text,
        contact_email=contact_email,
        salary_range=salary_range,
    )
    rule_risk_score = float(rule_result["rule_risk_score"])

    hybrid_score = round(
        max(0.0, min(100.0, ML_WEIGHT * ml_risk_score + RULE_WEIGHT * rule_risk_score)),
        2,
    )
    risk_category = classify_risk_category(hybrid_score)

    top_features = get_top_positive_tfidf_features(
        vectorized,
        vectorizer,
        model,
        top_n=5,
    )

    return {
        "fraud_probability": round(ml_probability, 4),
        "ml_risk_score": ml_risk_score,
        "ml_weighted_contribution": round(ML_WEIGHT * ml_risk_score, 2),
        "rule_risk_score": rule_risk_score,
        "rule_weighted_contribution": round(RULE_WEIGHT * rule_risk_score, 2),
        "hybrid_risk_score": hybrid_score,
        "risk_category": risk_category,
        "top_fraud_features": top_features,
        "triggered_rules": rule_result["triggered_rules"],
        "triggered_rule_count": rule_result["triggered_count"],
        "informational_notes": rule_result["informational_notes"],
    }
