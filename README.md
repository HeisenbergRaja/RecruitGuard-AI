# RecruitGuard AI

**Intelligent Recruitment Fraud Detection & Monitoring System**

RecruitGuard AI combines a **TF-IDF + Logistic Regression** model trained on the real **Employment Scam Aegean Dataset (EMSCAD)** with a **rule-based fraud detector** in a hybrid scoring engine (**70% ML risk + 30% rule risk**). It ships with a dark cybersecurity-style **Streamlit** dashboard across six integrated pages.

## Project Structure

```text
RecruitGuard/
├── app.py                        # 6-page cybersecurity-style Streamlit dashboard
├── requirements.txt              # Python dependencies
├── .streamlit/config.toml        # Dark navy & blue Streamlit theme
├── data/
│   └── fake_job_postings.csv     # EMSCAD dataset (17,880 job postings)
├── artifacts/
│   ├── fraud_model.joblib        # Saved Logistic Regression model
│   ├── tfidf_vectorizer.joblib   # Saved TF-IDF vectorizer (5,000 features, 1–2 n-grams)
│   ├── metrics.json              # Evaluation metrics & top fraud features
│   └── genuine_reference_index.joblib  # 13,611 genuine training postings for mutation checks
└── src/
    ├── preprocessing.py          # Text cleaning & column combination
    ├── detectors.py              # 7 heuristic fraud detection rules (Gmail not penalized)
    ├── train_model.py            # Training pipeline + clearly labeled synthetic fallback
    ├── risk_engine.py            # Reusable predict_job_fraud() & hybrid risk engine
    ├── drift_detector.py         # Bait-and-Switch Conversation Drift Detector
    ├── mutation_detector.py      # Hijacked Genuine Job Listing Detector
    └── timeline.py               # Local JSON-backed Recruitment Fraud Evidence Timeline
```

## Features (6 Dashboard Pages)

1. **Dashboard** — Live metrics from actual application activity (investigations, jobs analyzed, genuine vs. suspicious split, high-risk alerts, recent activity feed). No fabricated stats.
2. **Job Fraud Analyzer** — Hybrid risk score (0–100), Genuine / Potentially Fraudulent verdict, risk category (`0–34` Low, `35–59` Medium, `60–79` High, `80–100` Critical), ML probability vs. rule score, triggered rules, and top 5 positive TF-IDF features.
3. **Conversation Drift Detector** — Independently scores the original job posting and recruiter follow-up message, calculates `risk_change`, flags newly introduced red flags, and triggers **BAIT-AND-SWITCH ESCALATION ALERT** when `original < 35` and (`follow-up >= 60` or `change >= 30`).
4. **Listing Mutation Detector** — Compares suspected ads against genuine postings from the 80% training split only (`13,611` rows). Alerts **only** when cosine similarity `> 65%` **and** at least one high-risk modification is found.
5. **Evidence Timeline** — Create persistent investigations (`artifacts/evidence_timeline.json`), log events chronologically, track risk progression, and highlight the largest escalation event.
6. **Model Performance** — Real EMSCAD evaluation metrics, confusion matrix heatmap, full classification report, and top global TF-IDF fraud terms.

## Setup

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Train the model (only needed if `artifacts/` is missing):

```powershell
python src/train_model.py
```

Build the genuine reference index (auto-built on first run of Listing Mutation Detector if missing):

```powershell
python -c "from src.mutation_detector import build_genuine_reference_index; build_genuine_reference_index()"
```

## Launch

```powershell
python -m streamlit run app.py
```

If using the Miniforge environment on this machine directly:

```powershell
& "D:\miniforge\python.exe" -m streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

## Notes & Limitations

- The dataset is heavily imbalanced (`17,014` legitimate vs. `866` fraudulent postings). Using `class_weight="balanced"` prioritizes high **recall (~89.6%)** so fewer scams slip through, with moderate **precision (~61.8%)**.
- Standard personal email domains such as **Gmail** are explicitly **not** flagged as fraudulent on their own.
- Short informal follow-up emails may receive moderate/high ML noise because the model was trained on full job postings; always review ML probability alongside triggered rule indicators.
- If `data/fake_job_postings.csv` is missing, `src/train_model.py` generates a small clearly labeled synthetic fallback dataset strictly for prototype execution. Never report fallback metrics as EMSCAD results.
