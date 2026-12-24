"""Model training pipeline for RecruitGuard AI."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# Support running as `python src/train_model.py` or `python -m src.train_model`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import TEXT_COLUMNS, build_combined_series

DATA_PATH = PROJECT_ROOT / "data" / "fake_job_postings.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "fraud_model.joblib"
VECTORIZER_PATH = ARTIFACTS_DIR / "tfidf_vectorizer.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
SYNTHETIC_FALLBACK_PATH = PROJECT_ROOT / "data" / "synthetic_fallback_jobs.csv"


def _create_synthetic_fallback_dataset() -> pd.DataFrame:
    """Create a small, CLEARLY LABELED synthetic fallback dataset if EMSCAD CSV is missing."""
    print(
        "\n[WARNING] data/fake_job_postings.csv was NOT found!\n"
        "Generating a small SYNTHETIC FALLBACK dataset strictly for prototype testing.\n"
        "DO NOT represent these metrics or rows as real EMSCAD data.\n"
    )
    legit_rows = [
        {
            "title": "Software Engineer",
            "company_profile": "Cloud scale SaaS company building enterprise analytics platforms.",
            "description": "Design and maintain Python APIs, write automated tests, and collaborate in Agile sprints.",
            "requirements": "Bachelor degree in Computer Science, 2+ years Python, SQL, REST APIs, Git.",
            "benefits": "Health insurance, 401k matching, paid time off, flexible hybrid work.",
            "fraudulent": 0,
        },
        {
            "title": "Marketing Coordinator",
            "company_profile": "B2B digital marketing agency serving healthcare and fintech teams.",
            "description": "Coordinate campaign calendars, track SEO performance, and prepare monthly reports.",
            "requirements": "Strong written communication, Google Analytics experience, Excel skills.",
            "benefits": "Dental coverage, annual learning stipend, commuter benefits.",
            "fraudulent": 0,
        },
        {
            "title": "Junior Data Analyst",
            "company_profile": "Regional logistics firm modernizing fleet routing and warehouse forecasting.",
            "description": "Clean operational datasets, build Power BI dashboards, and support operations leads.",
            "requirements": "SQL, Python or R, statistics fundamentals, strong attention to detail.",
            "benefits": "Comprehensive medical plan, performance bonus, remote Fridays.",
            "fraudulent": 0,
        },
        {
            "title": "Customer Support Specialist",
            "company_profile": "E-commerce platform focused on sustainable home goods.",
            "description": "Help customers track orders, resolve billing tickets, and escalate product feedback.",
            "requirements": "2 years customer service, Zendesk familiarity, calm problem solver.",
            "benefits": "Paid sick leave, employee discount, home office stipend.",
            "fraudulent": 0,
        },
        {
            "title": "Frontend Developer",
            "company_profile": "Independent startup hired via founder@gmail.com to build mobile-first web tools.",
            "description": "Develop React and TypeScript interfaces with accessible design systems.",
            "requirements": "React, TypeScript, CSS, portfolio of deployed web applications.",
            "benefits": "Equity options, flexible schedule, annual team retreat.",
            "fraudulent": 0,
        },
    ]
    fraud_rows = [
        {
            "title": "Urgent Data Entry Work From Home",
            "company_profile": "Global hiring desk offering instant daily payouts.",
            "description": "Earn $500 per day typing simple forms. Pay a refundable registration fee to start today.",
            "requirements": "No experience required. Must message HR on WhatsApp immediately.",
            "benefits": "Guaranteed income, unlimited earning potential, daily wire transfer.",
            "fraudulent": 1,
        },
        {
            "title": "Remote Payroll Assistant",
            "company_profile": "Confidential international trading group.",
            "description": "Send your bank account number and routing number for direct payroll setup and deposit.",
            "requirements": "Immediate start. Contact hiring manager on Telegram @fast_jobs.",
            "benefits": "Make $3000 per week working 2 hours daily.",
            "fraudulent": 1,
        },
        {
            "title": "Online Typing Clerk",
            "company_profile": "Fast Cash Recruitment Services.",
            "description": "Security deposit required for laptop kit. Processing fee refundable after 30 days.",
            "requirements": "No interview needed. Send payment via Western Union or gift card.",
            "benefits": "Easy money, guaranteed weekly salary of $2500.",
            "fraudulent": 1,
        },
        {
            "title": "Virtual Administrative Agent",
            "company_profile": "Offshore business support network.",
            "description": "Purchase office software from our vendor using the check we mail and wire remaining funds.",
            "requirements": "Provide SSN and debit card details before orientation.",
            "benefits": "Earn $400 daily, no experience needed.",
            "fraudulent": 1,
        },
        {
            "title": "Part Time Package Reshipper",
            "company_profile": "Express Worldwide Logistics Desk.",
            "description": "Receive packages at home and forward labels. Contact recruiting@job-hire99.xyz.",
            "requirements": "Must pay onboarding fee via Bitcoin or Zelle for verification.",
            "benefits": "Huge weekly commissions and instant payouts.",
            "fraudulent": 1,
        },
    ]
    # Duplicate slightly with small index markers so stratified 80:20 split has enough samples
    rows = []
    for i in range(6):
        for r in legit_rows:
            copy = dict(r)
            copy["description"] = f"{r['description']} Ref cohort {i + 1}."
            rows.append(copy)
        for r in fraud_rows:
            copy = dict(r)
            copy["description"] = f"{r['description']} Ref cohort {i + 1}."
            rows.append(copy)

    df = pd.DataFrame(rows)
    df.to_csv(SYNTHETIC_FALLBACK_PATH, index=False)
    print(f"Saved synthetic fallback dataset to: {SYNTHETIC_FALLBACK_PATH}")
    return df


def load_dataset(data_path: Path = DATA_PATH) -> Tuple[pd.DataFrame, str, str]:
    """Load EMSCAD dataset if available; otherwise generate synthetic fallback."""
    if data_path.exists():
        df = pd.read_csv(data_path)
        return df, "EMSCAD (Real Dataset)", str(data_path)
    df = _create_synthetic_fallback_dataset()
    return df, "SYNTHETIC FALLBACK (NOT real EMSCAD data)", str(SYNTHETIC_FALLBACK_PATH)


def extract_top_global_features(
    vectorizer: TfidfVectorizer,
    model: LogisticRegression,
    top_n: int = 15,
) -> list[Dict[str, float | str]]:
    """Extract the highest-weighted positive fraud-associated TF-IDF terms."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]
    top_idx = np.argsort(coefs)[::-1][:top_n]
    return [
        {"feature": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
        for i in top_idx
    ]


def train_and_save(data_path: Path = DATA_PATH) -> Dict:
    """Train TF-IDF + Logistic Regression model, evaluate, and persist artifacts."""
    df, dataset_source, used_path = load_dataset(data_path)

    if "fraudulent" not in df.columns:
        raise ValueError(f"Expected target column 'fraudulent' in {used_path}.")

    # Ensure required text columns exist
    for col in TEXT_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    # Clean labels and drop missing targets if any
    df = df.dropna(subset=["fraudulent"]).copy()
    y = df["fraudulent"].astype(int)
    X_text = build_combined_series(df)

    print(f"Dataset source : {dataset_source}")
    print(f"Dataset path   : {used_path}")
    print(f"Total samples  : {len(df)}")
    print(f"Legitimate (0) : {int((y == 0).sum())}")
    print(f"Fraudulent (1) : {int((y == 1).sum())}")

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english",
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, y_prob))
    cm = confusion_matrix(y_test, y_pred).tolist()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    metrics = {
        "dataset_source": dataset_source,
        "dataset_path": used_path,
        "is_synthetic": "SYNTHETIC" in dataset_source,
        "total_samples": int(len(df)),
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "legitimate_count": int((y == 0).sum()),
        "fraudulent_count": int((y == 1).sum()),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": cm,
        "model_config": {
            "vectorizer": "TfidfVectorizer",
            "max_features": 5000,
            "ngram_range": [1, 2],
            "classifier": "LogisticRegression",
            "class_weight": "balanced",
            "max_iter": 1000,
            "split": "80:20 stratified",
            "random_state": 42,
        },
        "top_global_fraud_features": extract_top_global_features(vectorizer, model, top_n=15),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print("\n=== Test Set Evaluation Metrics ===")
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-Score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print("Confusion Matrix [[TN, FP], [FN, TP]]:")
    print(np.array(cm))
    print(f"\nSaved model      : {MODEL_PATH}")
    print(f"Saved vectorizer : {VECTORIZER_PATH}")
    print(f"Saved metrics    : {METRICS_PATH}")

    return metrics


if __name__ == "__main__":
    train_and_save()
