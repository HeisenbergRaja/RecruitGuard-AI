"""RecruitGuard AI – Cybersecurity-style Streamlit Dashboard (6 Integrated Pages)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from src.drift_detector import analyze_conversation_drift, get_drift_demo_samples
from src.mutation_detector import (
    detect_hijacked_listing,
    get_hijack_demo_samples,
    load_reference_index,
)
from src.preprocessing import build_combined_series
from src.risk_engine import (
    METRICS_PATH,
    MODEL_PATH,
    VECTORIZER_PATH,
    analyze_job_posting,
    load_artifacts,
    load_metrics,
)
from src.timeline import (
    EVENT_TYPES,
    add_event,
    create_investigation,
    delete_investigation,
    get_investigation,
    list_investigations,
    seed_sample_investigation,
    summarize_timeline,
)
from src.train_model import DATA_PATH, load_dataset, train_and_save

st.set_page_config(
    page_title="RecruitGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Dark Navy Cybersecurity Theme CSS
# ---------------------------------------------------------------------------
RISK_COLORS = {
    "Low": "#22c55e",       # Green
    "Medium": "#eab308",    # Yellow
    "High": "#f97316",      # Orange
    "Critical": "#ef4444",  # Red
}

NAVY_BG = "#070d1b"
CARD_BG = "#0f172a"
CARD_BORDER = "#1e293b"
ACCENT_BLUE = "#3b82f6"
TEXT_MAIN = "#e2e8f0"
TEXT_MUTED = "#94a3b8"

NAV_PAGES = [
    "Dashboard",
    "Job Fraud Analyzer",
    "Conversation Drift Detector",
    "Listing Mutation Detector",
    "Evidence Timeline",
    "Model Performance",
]

st.markdown(
    f"""
    <style>
        .stApp {{
            background-color: {NAVY_BG};
            color: {TEXT_MAIN};
        }}
        section[data-testid="stSidebar"] {{
            background-color: #0b1326;
            border-right: 1px solid {CARD_BORDER};
        }}
        div[data-testid="stMetric"] {{
            background-color: {CARD_BG};
            border: 1px solid {CARD_BORDER};
            border-radius: 10px;
            padding: 14px 16px;
        }}
        div[data-testid="stMetricLabel"] p {{
            color: {TEXT_MUTED} !important;
            font-size: 0.85rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        div[data-testid="stMetricValue"] {{
            color: #f8fafc !important;
        }}
        .rg-hero {{
            background: linear-gradient(135deg, #0f172a 0%, #112240 60%, #0d1f3d 100%);
            border: 1px solid #1e3a8a;
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 18px;
        }}
        .rg-hero h1 {{
            margin: 0;
            font-size: 1.85rem;
            color: #f8fafc;
            letter-spacing: -0.01em;
        }}
        .rg-hero p {{
            margin: 6px 0 0 0;
            color: #93c5fd;
            font-size: 0.95rem;
        }}
        .rg-card {{
            background-color: {CARD_BG};
            border: 1px solid {CARD_BORDER};
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 10px;
        }}
        .rg-badge {{
            display: inline-block;
            padding: 6px 16px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.95rem;
            letter-spacing: 0.02em;
            color: #0b1120;
            margin-bottom: 10px;
        }}
        .rg-section-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: #bfdbfe;
            margin: 8px 0 10px 0;
            border-bottom: 1px solid {CARD_BORDER};
            padding-bottom: 6px;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Demo Scenarios (always scored dynamically by real backend engines)
# ---------------------------------------------------------------------------
DEMO_SCENARIOS = {
    "demo_genuine": {
        "label": "1. Genuine Job Ad",
        "target_page": "Job Fraud Analyzer",
        "posting": {
            "title": "Senior Backend Software Engineer",
            "company_profile": (
                "Nimbus Analytics is a Series B cloud software company helping logistics teams "
                "monitor supply chain performance across North America and Europe."
            ),
            "description": (
                "Design Python microservices, optimize PostgreSQL queries, build automated test "
                "suites, and collaborate with product and frontend teammates in Agile sprints."
            ),
            "requirements": (
                "3+ years experience with Python, FastAPI or Django, SQL, Docker, and Git. "
                "Bachelor's degree in Computer Science or equivalent practical experience."
            ),
            "benefits": (
                "Comprehensive health, dental, and vision insurance, 401(k) match, paid parental "
                "leave, annual learning budget, and flexible hybrid schedule."
            ),
            "contact_email": "careers@nimbusanalytics.example",
            "salary_range": "$125,000 - $145,000 / year",
        },
    },
    "demo_fraud_telegram": {
        "label": "2. Fraud Ad (Fees + Telegram)",
        "target_page": "Job Fraud Analyzer",
        "posting": {
            "title": "Work From Home Data Entry Clerk – Urgent Hiring",
            "company_profile": (
                "Global Cash Rewards Recruitment Desk offers instant home-based typing jobs "
                "with daily payouts and zero interviews."
            ),
            "description": (
                "Earn $500 per day typing simple online forms! Candidates must pay a refundable "
                "registration fee of $75 before onboarding and contact our HR manager on Telegram "
                "@fast_jobs_hr immediately. Also send your bank account number for daily wire "
                "transfer payouts."
            ),
            "requirements": (
                "No experience required! Immediate start. Contact us on Telegram or email "
                "hiring@fast-jobs-99.xyz."
            ),
            "benefits": (
                "Guaranteed income, unlimited earning potential, work only 2 hours per day."
            ),
            "contact_email": "hiring@fast-jobs-99.xyz",
            "salary_range": "$500 / day",
        },
    },
    "demo_drift": {
        "label": "3. Drift: Genuine → Payment Demand",
        "target_page": "Conversation Drift Detector",
        # Uses real demo input from drift_detector.py
    },
}


# ---------------------------------------------------------------------------
# Helpers & Real Activity Tracking (no fabricated metrics)
# ---------------------------------------------------------------------------
def _dark_plotly_layout(fig: go.Figure, height: int = 300, title: str = "") -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        font=dict(color=TEXT_MAIN),
        height=height,
        title=dict(text=title, font=dict(color="#bfdbfe", size=15)) if title else None,
        margin=dict(l=20, r=20, t=42 if title else 20, b=25),
    )
    return fig


def _record_activity(
    module: str,
    title: str,
    risk_score: float,
    risk_category: str,
    classification: str,
    alert_triggered: bool = False,
) -> None:
    """Record genuine runtime analysis activity into session state."""
    st.session_state.setdefault("activity_log", [])
    st.session_state["activity_log"].insert(
        0,
        {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "module": module,
            "title": (title or "Untitled")[:70],
            "risk_score": round(float(risk_score), 1),
            "risk_category": risk_category,
            "classification": classification,
            "alert_triggered": bool(alert_triggered),
        },
    )
    # Keep recent 100 entries in memory
    st.session_state["activity_log"] = st.session_state["activity_log"][:100]


def _render_risk_badge(category: str, score: float, verdict: str | None = None) -> None:
    color = RISK_COLORS.get(category, ACCENT_BLUE)
    text_color = "#070d1b" if category in ("Low", "Medium") else "#ffffff"
    extra = f" · {verdict}" if verdict else ""
    st.markdown(
        f"""
        <span class="rg-badge" style="background-color:{color}; color:{text_color};">
            {category.upper()} RISK ({score:.1f} / 100){extra}
        </span>
        """,
        unsafe_allow_html=True,
    )


def ensure_artifacts_ready() -> bool:
    """Ensure trained model artifacts exist; offer one-click training if missing."""
    if MODEL_PATH.exists() and VECTORIZER_PATH.exists() and METRICS_PATH.exists():
        return True
    st.warning("Trained model artifacts are missing in `artifacts/`.")
    if st.button("Train Model Now", type="primary"):
        with st.spinner("Training TF-IDF + Logistic Regression model..."):
            train_and_save()
        st.success("Training complete! Reloading dashboard...")
        st.rerun()
    return False


@st.cache_data(show_spinner=False)
def compute_classification_report_df() -> pd.DataFrame:
    """Compute actual test-set classification report using the saved model and exact 80:20 split."""
    model, vectorizer = load_artifacts()
    df, _, _ = load_dataset(DATA_PATH)
    df = df.dropna(subset=["fraudulent"]).copy()
    y = df["fraudulent"].astype(int)
    X_text = build_combined_series(df)
    _, X_test_text, _, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42, stratify=y
    )
    X_test = vectorizer.transform(X_test_text)
    y_pred = model.predict(X_test)
    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=["Genuine (0)", "Fraudulent (1)"],
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for label, vals in report_dict.items():
        if isinstance(vals, dict):
            rows.append(
                {
                    "Class / Summary": label,
                    "Precision": round(vals["precision"], 4),
                    "Recall": round(vals["recall"], 4),
                    "F1-Score": round(vals["f1-score"], 4),
                    "Support": int(vals["support"]),
                }
            )
    return pd.DataFrame(rows)


def _apply_demo_scenario(scenario_key: str) -> None:
    """Populate real inputs for a demo scenario, switch page, and run the real engine."""
    if scenario_key in ("demo_genuine", "demo_fraud_telegram"):
        posting = DEMO_SCENARIOS[scenario_key]["posting"]
        for field in (
            "title",
            "company_profile",
            "description",
            "requirements",
            "benefits",
            "contact_email",
            "salary_range",
        ):
            st.session_state[f"an_{field}"] = posting.get(field, "")
        res = analyze_job_posting(posting)
        st.session_state["last_analyzer_result"] = res
        classification = "Genuine" if res["hybrid_risk_score"] < 35 else "Potentially Fraudulent"
        _record_activity(
            module="Job Fraud Analyzer",
            title=posting["title"],
            risk_score=res["hybrid_risk_score"],
            risk_category=res["risk_category"],
            classification=classification,
            alert_triggered=res["risk_category"] in ("High", "Critical"),
        )
        st.session_state["nav_page"] = "Job Fraud Analyzer"
        st.session_state["nav_radio"] = "Job Fraud Analyzer"
    elif scenario_key == "demo_drift":
        drift_demo = get_drift_demo_samples()["Classic Bait-and-Switch Scam"]
        orig = drift_demo["original_posting"]
        for field in (
            "title",
            "company_profile",
            "description",
            "requirements",
            "benefits",
            "contact_email",
            "salary_range",
        ):
            st.session_state[f"drift_orig_{field}"] = orig.get(field, "")
        st.session_state["drift_follow_up"] = drift_demo["follow_up_message"]
        res = analyze_conversation_drift(orig, drift_demo["follow_up_message"])
        st.session_state["last_drift_result"] = res
        _record_activity(
            module="Conversation Drift",
            title=f"{orig['title']} → Follow-Up",
            risk_score=res["follow_up_risk"],
            risk_category=res["follow_up_analysis"]["risk_category"],
            classification="Escalation Alert" if res["alert_triggered"] else "Normal Drift",
            alert_triggered=res["alert_triggered"],
        )
        st.session_state["nav_page"] = "Conversation Drift Detector"
        st.session_state["nav_radio"] = "Conversation Drift Detector"


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def build_gauge_chart(score: float, category: str) -> go.Figure:
    color = RISK_COLORS.get(category, ACCENT_BLUE)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 34, "color": "#f8fafc"}},
            title={"text": f"Hybrid Risk Score ({category})", "font": {"size": 16, "color": "#bfdbfe"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": TEXT_MUTED},
                "bar": {"color": color},
                "bgcolor": "#0f172a",
                "bordercolor": CARD_BORDER,
                "steps": [
                    {"range": [0, 34], "color": "rgba(34,197,94,0.22)"},
                    {"range": [34, 59], "color": "rgba(234,179,8,0.22)"},
                    {"range": [59, 79], "color": "rgba(249,115,22,0.24)"},
                    {"range": [79, 100], "color": "rgba(239,68,68,0.26)"},
                ],
                "threshold": {
                    "line": {"color": "#f8fafc", "width": 3},
                    "thickness": 0.75,
                    "value": score,
                },
            },
        )
    )
    return _dark_plotly_layout(fig, height=275)


def build_contribution_chart(ml_contrib: float, rule_contrib: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="ML Risk (70% weight)",
            y=["Hybrid Score"],
            x=[ml_contrib],
            orientation="h",
            marker_color=ACCENT_BLUE,
            text=[f"{ml_contrib:.1f} pts"],
            textposition="inside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Rule Risk (30% weight)",
            y=["Hybrid Score"],
            x=[rule_contrib],
            orientation="h",
            marker_color="#f97316",
            text=[f"{rule_contrib:.1f} pts"],
            textposition="inside",
        )
    )
    fig.update_layout(
        barmode="stack",
        xaxis=dict(range=[0, 100], title="Points contributed to Hybrid Risk Score (0–100)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
    )
    return _dark_plotly_layout(fig, height=140)


def build_confusion_matrix_chart(cm: List[List[int]]) -> go.Figure:
    fig = px.imshow(
        cm,
        x=["Predicted Genuine (0)", "Predicted Fraud (1)"],
        y=["Actual Genuine (0)", "Actual Fraud (1)"],
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
    )
    fig.update_layout(coloraxis_showscale=False)
    return _dark_plotly_layout(fig, height=340, title="Confusion Matrix (20% Stratified Test Split)")


# ---------------------------------------------------------------------------
# Page 1: Dashboard
# ---------------------------------------------------------------------------
def render_dashboard_page() -> None:
    st.markdown(
        """
        <div class="rg-hero">
            <h1>🛡️ RecruitGuard AI — Security Command Center</h1>
            <p>Real-time recruitment fraud detection powered by EMSCAD TF-IDF + Logistic Regression (70%) and heuristic risk rules (30%).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    investigations = list_investigations()
    activity: List[Dict[str, Any]] = st.session_state.get("activity_log", [])

    total_investigations = len(investigations)
    # Count real analyses run in this session (Job Analyzer, Mutation Checks, Drift Runs)
    jobs_analyzed = len(activity)
    genuine_count = sum(
        1 for a in activity if not a["alert_triggered"] and a["risk_category"] == "Low"
    )
    suspicious_count = sum(
        1 for a in activity if a["alert_triggered"] or a["risk_category"] in ("Medium", "High", "Critical")
    )
    high_risk_alerts = sum(
        1
        for a in activity
        if a["alert_triggered"] or a["risk_category"] in ("High", "Critical")
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Investigations", str(total_investigations))
    c2.metric("Jobs / Events Analyzed", str(jobs_analyzed))
    c3.metric("Genuine vs Suspicious", f"{genuine_count} / {suspicious_count}")
    c4.metric("High-Risk Alerts", str(high_risk_alerts))

    st.caption(
        "All dashboard counts reflect **actual runtime activity** and saved local investigations — no statistics are invented."
    )

    left_col, right_col = st.columns([1.05, 1.35])
    with left_col:
        st.markdown('<div class="rg-section-title">Classification Breakdown</div>', unsafe_allow_html=True)
        if jobs_analyzed > 0:
            cat_counts = pd.DataFrame(activity)["risk_category"].value_counts().reset_index()
            cat_counts.columns = ["Risk Category", "Count"]
            fig_pie = px.pie(
                cat_counts,
                names="Risk Category",
                values="Count",
                hole=0.52,
                color="Risk Category",
                color_discrete_map=RISK_COLORS,
            )
            _dark_plotly_layout(fig_pie, height=290, title="Analyzed Risk Distribution")
            st.plotly_chart(fig_pie, width="stretch")
        else:
            st.info(
                "No job postings have been analyzed yet in this session. "
                "Use a **Quick Demo Scenario** in the sidebar or open **Job Fraud Analyzer** to see live charts."
            )

    with right_col:
        st.markdown('<div class="rg-section-title">Quick Launch — Live Demo Scenarios</div>', unsafe_allow_html=True)
        st.caption("Each demo button populates inputs and executes the real detection engine.")
        d1, d2, d3 = st.columns(3)
        if d1.button("Demo 1\nGenuine Ad", key="dash_demo_1", width="stretch", on_click=_apply_demo_scenario, args=("demo_genuine",)):
            pass
        if d2.button("Demo 2\nFraud Ad", key="dash_demo_2", width="stretch", on_click=_apply_demo_scenario, args=("demo_fraud_telegram",)):
            pass
        if d3.button("Demo 3\nDrift Alert", key="dash_demo_3", width="stretch", on_click=_apply_demo_scenario, args=("demo_drift",)):
            pass

        st.markdown('<div class="rg-section-title">Recent Investigation & Analysis Activity</div>', unsafe_allow_html=True)
        recent_rows: List[Dict[str, Any]] = []
        for a in activity[:8]:
            recent_rows.append(
                {
                    "Time": a["timestamp"],
                    "Module": a["module"],
                    "Target": a["title"],
                    "Risk Score": f"{a['risk_score']:.1f}",
                    "Category": a["risk_category"],
                    "Status": a["classification"],
                }
            )
        for inv in investigations[:5]:
            recent_rows.append(
                {
                    "Time": inv["created_at"][:19].replace("T", " ") + " UTC",
                    "Module": "Evidence Timeline",
                    "Target": inv["name"],
                    "Risk Score": "—",
                    "Category": "Case",
                    "Status": f"{inv['event_count']} event(s)",
                }
            )

        if recent_rows:
            st.dataframe(pd.DataFrame(recent_rows), width="stretch", hide_index=True)
        else:
            st.info("No recent activity recorded yet.")

    metrics = load_metrics()
    if metrics:
        st.markdown('<div class="rg-section-title">Active Detection Model Snapshot</div>', unsafe_allow_html=True)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Dataset", "EMSCAD" if not metrics.get("is_synthetic") else "Synthetic")
        m2.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        m3.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
        m4.metric("Recall", f"{metrics['recall'] * 100:.2f}%")
        m5.metric("F1-Score", f"{metrics['f1_score'] * 100:.2f}%")


# ---------------------------------------------------------------------------
# Page 2: Job Fraud Analyzer
# ---------------------------------------------------------------------------
def render_analyzer_page() -> None:
    st.markdown("## 🔍 Job Fraud Analyzer")
    st.caption(
        "Evaluates a job posting with the hybrid engine (**70% ML probability + 30% rule score**) "
        "and highlights the top 5 positive fraud-associated TF-IDF features."
    )

    d1, d2 = st.columns(2)
    d1.button("Load Demo 1: Genuine Job Ad", key="an_demo_1", width="stretch", on_click=_apply_demo_scenario, args=("demo_genuine",))
    d2.button("Load Demo 2: Fraud Ad (Fees + Telegram)", key="an_demo_2", width="stretch", on_click=_apply_demo_scenario, args=("demo_fraud_telegram",))

    defaults = DEMO_SCENARIOS["demo_genuine"]["posting"]
    for field in (
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits",
        "contact_email",
        "salary_range",
    ):
        st.session_state.setdefault(f"an_{field}", defaults.get(field, ""))

    with st.form("analyzer_form"):
        c1, c2 = st.columns([2, 1])
        title = c1.text_input("Job Title", key="an_title")
        contact_email = c2.text_input("Contact Email (optional)", key="an_contact_email")

        c3, c4 = st.columns([2, 1])
        company_profile = c3.text_area("Company / Profile", height=90, key="an_company_profile")
        salary_range = c4.text_input("Salary Range (optional)", key="an_salary_range")

        description = st.text_area("Job Description", height=130, key="an_description")
        r1, r2 = st.columns(2)
        requirements = r1.text_area("Requirements", height=105, key="an_requirements")
        benefits = r2.text_area("Benefits (optional)", height=105, key="an_benefits")

        submitted = st.form_submit_button("Analyze Job Posting", type="primary", width="stretch")

    if submitted:
        posting = {
            "title": title,
            "company_profile": company_profile,
            "description": description,
            "requirements": requirements,
            "benefits": benefits,
            "contact_email": contact_email,
            "salary_range": salary_range,
        }
        res = analyze_job_posting(posting)
        st.session_state["last_analyzer_result"] = res
        classification = "Genuine" if res["hybrid_risk_score"] < 35 else "Potentially Fraudulent"
        _record_activity(
            module="Job Fraud Analyzer",
            title=title or "Untitled Posting",
            risk_score=res["hybrid_risk_score"],
            risk_category=res["risk_category"],
            classification=classification,
            alert_triggered=res["risk_category"] in ("High", "Critical"),
        )

    res = st.session_state.get("last_analyzer_result")
    if not res:
        st.info("Enter job posting details and click **Analyze Job Posting**, or load a demo scenario above.")
        return

    st.divider()
    verdict = "Genuine" if res["hybrid_risk_score"] < 35 else "Potentially Fraudulent"
    _render_risk_badge(res["risk_category"], res["hybrid_risk_score"], verdict=verdict)

    left, right = st.columns([1.05, 1.35])
    with left:
        st.plotly_chart(build_gauge_chart(res["hybrid_risk_score"], res["risk_category"]), width="stretch")
    with right:
        m1, m2 = st.columns(2)
        m1.metric("Classification", verdict)
        m2.metric("Fraud Risk Score", f"{res['hybrid_risk_score']:.1f} / 100")
        m3, m4 = st.columns(2)
        m3.metric("ML Fraud Probability", f"{res['fraud_probability'] * 100:.2f}%")
        m4.metric("Rule Risk Score", f"{res['rule_risk_score']:.1f} / 100")
        st.plotly_chart(
            build_contribution_chart(res["ml_weighted_contribution"], res["rule_weighted_contribution"]),
            width="stretch",
        )
        st.caption("Risk Tiers: **0–34** Low · **35–59** Medium · **60–79** High · **80–100** Critical")

    for note in res.get("informational_notes", []):
        st.info(note)

    exp_l, exp_r = st.columns(2)
    with exp_l:
        st.markdown('<div class="rg-section-title">Top 5 Suspicious TF-IDF Features</div>', unsafe_allow_html=True)
        feats = res["top_fraud_features"]
        if feats:
            feat_df = pd.DataFrame(feats)
            fig_f = px.bar(
                feat_df.iloc[::-1],
                x="contribution",
                y="feature",
                orientation="h",
                color="contribution",
                color_continuous_scale="Reds",
                labels={"contribution": "TF-IDF × Coef", "feature": "Feature"},
            )
            fig_f.update_layout(coloraxis_showscale=False)
            _dark_plotly_layout(fig_f, height=250)
            st.plotly_chart(fig_f, width="stretch")
            st.dataframe(feat_df, width="stretch", hide_index=True)
        else:
            st.success("No positive fraud-associated TF-IDF features active in this posting.")

    with exp_r:
        st.markdown(
            f'<div class="rg-section-title">Triggered Fraud Indicators ({res["triggered_rule_count"]})</div>',
            unsafe_allow_html=True,
        )
        if res["triggered_rules"]:
            for rule in res["triggered_rules"]:
                sev_col = RISK_COLORS.get(rule["severity"].capitalize(), "#ef4444")
                st.markdown(
                    f"""
                    <div class="rg-card" style="border-left:4px solid {sev_col};">
                        <div style="font-weight:700; color:#f8fafc;">
                            {rule['category']}
                            <span style="float:right; color:{sev_col};">+{rule['points']} pts</span>
                        </div>
                        <div style="font-size:0.87rem; color:{TEXT_MUTED}; margin-top:4px;">{rule['explanation']}</div>
                        <div style="font-size:0.8rem; color:#93c5fd; margin-top:4px;">Matched: <code>{rule['matched_text']}</code></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.success("No rule-based fraud indicators were triggered.")


# ---------------------------------------------------------------------------
# Page 3: Conversation Drift Detector
# ---------------------------------------------------------------------------
def render_drift_page() -> None:
    st.markdown("## 🔀 Conversation Drift Detector")
    st.caption(
        "Scores the original job posting and recruiter follow-up independently. "
        "Triggers **BAIT-AND-SWITCH ESCALATION ALERT** when original risk `< 35` AND "
        "(follow-up risk `≥ 60` OR risk change `≥ +30`)."
    )

    demos = get_drift_demo_samples()
    dcols = st.columns(len(demos))
    for col, (name, payload) in zip(dcols, demos.items()):
        if col.button(f"Load: {name}", key=f"dr_demo_{name}", width="stretch"):
            orig = payload["original_posting"]
            for field in (
                "title",
                "company_profile",
                "description",
                "requirements",
                "benefits",
                "contact_email",
                "salary_range",
            ):
                st.session_state[f"drift_orig_{field}"] = orig.get(field, "")
            st.session_state["drift_follow_up"] = payload["follow_up_message"]
            res = analyze_conversation_drift(orig, payload["follow_up_message"])
            st.session_state["last_drift_result"] = res
            _record_activity(
                module="Conversation Drift",
                title=f"{orig['title']} → Follow-Up",
                risk_score=res["follow_up_risk"],
                risk_category=res["follow_up_analysis"]["risk_category"],
                classification="Escalation Alert" if res["alert_triggered"] else "Normal Drift",
                alert_triggered=res["alert_triggered"],
            )
            st.rerun()

    default_demo = demos["Classic Bait-and-Switch Scam"]
    for field in (
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits",
        "contact_email",
        "salary_range",
    ):
        st.session_state.setdefault(f"drift_orig_{field}", default_demo["original_posting"].get(field, ""))
    st.session_state.setdefault("drift_follow_up", default_demo["follow_up_message"])

    with st.form("drift_form"):
        left, right = st.columns(2)
        with left:
            st.markdown("#### Original Job Posting")
            o_title = st.text_input("Job Title", key="drift_orig_title")
            o_email = st.text_input("Contact Email (optional)", key="drift_orig_contact_email")
            o_salary = st.text_input("Salary Range (optional)", key="drift_orig_salary_range")
            o_company = st.text_area("Company Profile", height=80, key="drift_orig_company_profile")
            o_desc = st.text_area("Description", height=110, key="drift_orig_description")
            o_req = st.text_area("Requirements", height=80, key="drift_orig_requirements")
            o_ben = st.text_area("Benefits", height=70, key="drift_orig_benefits")
        with right:
            st.markdown("#### Recruiter Follow-Up Message")
            follow_up = st.text_area(
                "Paste follow-up email, chat message, or offer text",
                height=345,
                key="drift_follow_up",
            )
            st.caption("Include exact emails, payment instructions, or messaging redirects.")

        run_drift = st.form_submit_button("Analyze Conversation Drift", type="primary", width="stretch")

    if run_drift:
        orig_posting = {
            "title": o_title,
            "company_profile": o_company,
            "description": o_desc,
            "requirements": o_req,
            "benefits": o_ben,
            "contact_email": o_email,
            "salary_range": o_salary,
        }
        res = analyze_conversation_drift(orig_posting, follow_up)
        st.session_state["last_drift_result"] = res
        _record_activity(
            module="Conversation Drift",
            title=f"{o_title or 'Job'} → Follow-Up",
            risk_score=res["follow_up_risk"],
            risk_category=res["follow_up_analysis"]["risk_category"],
            classification="Escalation Alert" if res["alert_triggered"] else "Normal Drift",
            alert_triggered=res["alert_triggered"],
        )

    res = st.session_state.get("last_drift_result")
    if not res:
        st.info("Click **Analyze Conversation Drift** or load a demo scenario above to score both texts.")
        return

    st.divider()
    if res["alert_triggered"]:
        st.error(f"🚨 **{res['alert_title']}** — {res['explanation']}")
    else:
        st.success(f"No Bait-and-Switch Escalation Alert — {res['explanation']}")

    m1, m2, m3 = st.columns(3)
    m1.metric("Original Risk", f"{res['original_risk']:.1f} / 100", res["original_analysis"]["risk_category"], delta_color="off")
    m2.metric("Follow-Up Risk", f"{res['follow_up_risk']:.1f} / 100", res["follow_up_analysis"]["risk_category"], delta_color="off")
    m3.metric("Risk Difference", f"{res['risk_change']:+.1f} pts", delta=f"{res['risk_change']:+.1f} pts", delta_color="inverse")

    fig_cmp = go.Figure(
        data=[
            go.Bar(
                x=["Original Posting", "Recruiter Follow-Up"],
                y=[res["original_risk"], res["follow_up_risk"]],
                marker_color=[
                    RISK_COLORS.get(res["original_analysis"]["risk_category"], ACCENT_BLUE),
                    RISK_COLORS.get(res["follow_up_analysis"]["risk_category"], "#ef4444"),
                ],
                text=[f"{res['original_risk']:.1f}", f"{res['follow_up_risk']:.1f}"],
                textposition="outside",
            )
        ]
    )
    fig_cmp.add_hline(y=35, line_dash="dash", line_color="#22c55e", annotation_text="Original < 35")
    fig_cmp.add_hline(y=60, line_dash="dash", line_color="#ef4444", annotation_text="Follow-Up ≥ 60")
    fig_cmp.update_layout(yaxis=dict(range=[0, 114], title="Hybrid Risk Score"))
    _dark_plotly_layout(fig_cmp, height=285, title="Original vs. Follow-Up Risk Comparison")
    st.plotly_chart(fig_cmp, width="stretch")

    st.markdown('<div class="rg-section-title">Newly Introduced Red Flags</div>', unsafe_allow_html=True)
    if res["newly_introduced_elements"]:
        for el in res["newly_introduced_elements"]:
            sev_col = RISK_COLORS.get(el["severity"].capitalize(), "#eab308")
            st.markdown(
                f"""
                <div class="rg-card" style="border-left:4px solid {sev_col};">
                    <div style="font-weight:700; color:#f8fafc;">{el['category']}</div>
                    <div style="font-size:0.87rem; color:{TEXT_MUTED}; margin-top:3px;">{el['explanation']}</div>
                    <div style="font-size:0.8rem; color:#93c5fd; margin-top:3px;">Detected: <code>{el['matched_text']}</code></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("No new suspicious rules or personal email shifts detected in the follow-up message.")


# ---------------------------------------------------------------------------
# Page 4: Listing Mutation Detector
# ---------------------------------------------------------------------------
def render_mutation_page() -> None:
    st.markdown("## 🧬 Listing Mutation Detector")
    st.caption(
        "Compares suspected postings against genuine postings from the **80% training split only**. "
        "Triggers a hijacked-listing alert **only when similarity > 65% AND at least one high-risk modification** is found."
    )

    ref_index = load_reference_index()
    st.caption(f"Reference index: **{ref_index['count']:,}** genuine EMSCAD training postings loaded.")

    demos = get_hijack_demo_samples(ref_index)
    dcols = st.columns(len(demos))
    for col, (name, payload) in zip(dcols, demos.items()):
        if col.button(f"Load: {name}", key=f"mut_demo_{name}", width="stretch"):
            for field in (
                "title",
                "company_profile",
                "description",
                "requirements",
                "benefits",
                "contact_email",
                "salary_range",
            ):
                st.session_state[f"mut_{field}"] = payload.get(field, "")
            res = detect_hijacked_listing(payload, reference_index=ref_index)
            st.session_state["last_mutation_result"] = res
            _record_activity(
                module="Mutation Detector",
                title=payload.get("title", "Suspected Listing"),
                risk_score=res["submitted_analysis"]["hybrid_risk_score"],
                risk_category=res["submitted_analysis"]["risk_category"],
                classification="Hijacked Alert" if res["alert_triggered"] else "No Hijacking",
                alert_triggered=res["alert_triggered"],
            )
            st.rerun()

    default_mut = demos["Hijacked Genuine Listing (Tampered Copy)"]
    for field in (
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits",
        "contact_email",
        "salary_range",
    ):
        st.session_state.setdefault(f"mut_{field}", default_mut.get(field, ""))

    with st.form("mutation_form"):
        c1, c2 = st.columns([2, 1])
        m_title = c1.text_input("Job Title", key="mut_title")
        m_email = c2.text_input("Contact Email (optional)", key="mut_contact_email")
        m_company = st.text_area("Company Profile", height=80, key="mut_company_profile")
        m_desc = st.text_area("Job Description", height=130, key="mut_description")
        r1, r2 = st.columns(2)
        m_req = r1.text_area("Requirements", height=85, key="mut_requirements")
        m_ben = r2.text_area("Benefits", height=85, key="mut_benefits")
        m_salary = st.text_input("Salary Range (optional)", key="mut_salary_range")
        run_mut = st.form_submit_button("Check for Hijacking Mutations", type="primary", width="stretch")

    if run_mut:
        posting = {
            "title": m_title,
            "company_profile": m_company,
            "description": m_desc,
            "requirements": m_req,
            "benefits": m_ben,
            "contact_email": m_email,
            "salary_range": m_salary,
        }
        res = detect_hijacked_listing(posting, reference_index=ref_index)
        st.session_state["last_mutation_result"] = res
        _record_activity(
            module="Mutation Detector",
            title=m_title or "Suspected Listing",
            risk_score=res["submitted_analysis"]["hybrid_risk_score"],
            risk_category=res["submitted_analysis"]["risk_category"],
            classification="Hijacked Alert" if res["alert_triggered"] else "No Hijacking",
            alert_triggered=res["alert_triggered"],
        )

    res = st.session_state.get("last_mutation_result")
    if not res:
        st.info("Click **Check for Hijacking Mutations** or load a reference demo above.")
        return

    st.divider()
    if res["alert_triggered"]:
        st.error(f"🚨 **{res['alert_status']}** — {res['explanation']}")
    elif res["similarity_pct"] > res["similarity_threshold"]:
        st.success(f"✅ **{res['alert_status']}** — {res['explanation']}")
    else:
        st.info(f"ℹ️ **{res['alert_status']}** — {res['explanation']}")

    ref = res["closest_reference"]
    k1, k2, k3 = st.columns(3)
    k1.metric("Cosine Similarity", f"{res['similarity_pct']:.2f}%", "Threshold: > 65%")
    k2.metric("High-Risk Modifications", str(len(res["high_risk_modifications"])))
    k3.metric("Submitted Hybrid Risk", f"{res['submitted_analysis']['hybrid_risk_score']:.1f} / 100", res["submitted_analysis"]["risk_category"], delta_color="off")

    st.markdown(f"**Closest Genuine Training Listing:** `job_id={ref['job_id']}` — *{ref['title']}*")

    # Hijacking criteria checklist
    sim_ok = res["similarity_pct"] > res["similarity_threshold"]
    mod_ok = len(res["high_risk_modifications"]) > 0
    st.markdown(
        f"""
        <div class="rg-card">
            <strong>Hijacking Criteria Check:</strong><br/>
            • Similarity &gt; 65%: <strong style="color:{'#f97316' if sim_ok else '#22c55e'};">{'MET' if sim_ok else 'NOT MET'} ({res['similarity_pct']:.2f}%)</strong><br/>
            • High-risk modification detected: <strong style="color:{'#ef4444' if mod_ok else '#22c55e'};">{'MET' if mod_ok else 'NOT MET'} ({len(res['high_risk_modifications'])})</strong><br/>
            • Alert verdict: <strong style="color:{'#ef4444' if res['alert_triggered'] else '#22c55e'};">{'ALERT TRIGGERED' if res['alert_triggered'] else 'NOT FLAGGED (high similarity alone is never fraud)'}</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_mod, right_cmp = st.columns(2)
    with left_mod:
        st.markdown('<div class="rg-section-title">Suspicious Modifications</div>', unsafe_allow_html=True)
        if res["high_risk_modifications"]:
            for mod in res["high_risk_modifications"]:
                sev_col = RISK_COLORS.get(mod["severity"].capitalize(), "#ef4444")
                st.markdown(
                    f"""
                    <div class="rg-card" style="border-left:4px solid {sev_col};">
                        <div style="font-weight:700; color:#f8fafc;">{mod['label']}</div>
                        <div style="font-size:0.86rem; color:{TEXT_MUTED}; margin-top:3px;">{mod['explanation']}</div>
                        <div style="font-size:0.79rem; color:#93c5fd; margin-top:4px;">
                            Ref: <code>{mod['reference_evidence']}</code> → New: <code>{mod['submitted_evidence']}</code>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.success("No high-risk modifications detected compared to the closest genuine posting.")

    with right_cmp:
        st.markdown('<div class="rg-section-title">Contact & Channel Comparison</div>', unsafe_allow_html=True)
        cmp_df = pd.DataFrame(
            [
                {
                    "Channel": "Official / Other Emails",
                    "Reference": ", ".join(res["reference_contacts"]["official_emails"] or res["reference_contacts"]["email_placeholders"]) or "None",
                    "Submitted": ", ".join(res["submitted_contacts"]["official_emails"]) or "None",
                },
                {
                    "Channel": "Personal / Free Emails",
                    "Reference": ", ".join(res["reference_contacts"]["personal_emails"]) or "None",
                    "Submitted": ", ".join(res["submitted_contacts"]["personal_emails"]) or "None",
                },
                {
                    "Channel": "Websites / URLs",
                    "Reference": ", ".join(res["reference_contacts"]["urls"][:3]) or "None",
                    "Submitted": ", ".join(res["submitted_contacts"]["urls"][:3]) or "None",
                },
                {
                    "Channel": "Messaging Apps",
                    "Reference": ", ".join(res["reference_contacts"]["messaging"]) or "None",
                    "Submitted": ", ".join(res["submitted_contacts"]["messaging"]) or "None",
                },
            ]
        )
        st.dataframe(cmp_df, width="stretch", hide_index=True)

    with st.expander("Text Differences (Reference vs. Submitted)"):
        if res["diff_lines"]:
            html_rows = []
            for d in res["diff_lines"]:
                if d["type"] == "added":
                    html_rows.append(
                        f"<div style='background:rgba(239,68,68,0.18); color:#fca5a5; padding:4px 8px; margin:2px 0; border-radius:4px; font-family:monospace; font-size:0.83rem;'>+ {d['text']}</div>"
                    )
                else:
                    html_rows.append(
                        f"<div style='background:rgba(34,197,94,0.16); color:#86efac; padding:4px 8px; margin:2px 0; border-radius:4px; font-family:monospace; font-size:0.83rem;'>- {d['text']}</div>"
                    )
            st.markdown("".join(html_rows), unsafe_allow_html=True)
        else:
            st.success("Exact text match with the genuine reference posting.")


# ---------------------------------------------------------------------------
# Page 5: Evidence Timeline
# ---------------------------------------------------------------------------
def render_timeline_page() -> None:
    st.markdown("## 🕒 Evidence Timeline")
    st.caption(
        "Create persistent recruitment fraud investigations (`artifacts/evidence_timeline.json`), "
        "log events chronologically, monitor risk progression, and pinpoint the largest escalation."
    )

    c_create, c_seed = st.columns([3, 1.3])
    with c_create.expander("➕ Create New Investigation", expanded=False):
        with st.form("create_inv_form"):
            new_name = st.text_input("Investigation Name", placeholder="e.g., Remote Operations Case")
            new_desc = st.text_input("Description (optional)")
            if st.form_submit_button("Create Investigation", type="primary"):
                if new_name.strip():
                    inv = create_investigation(new_name, new_desc)
                    st.session_state["selected_inv_id"] = inv["investigation_id"]
                    st.success(f"Created investigation: {inv['name']}")
                    st.rerun()
                else:
                    st.warning("Please enter an investigation name.")

    with c_seed:
        if st.button("Load Demo Case", width="stretch"):
            seeded = seed_sample_investigation()
            st.session_state["selected_inv_id"] = seeded["investigation_id"]
            st.success("Demo case created and scored using the real engine.")
            st.rerun()

    investigations = list_investigations()
    if not investigations:
        st.info("No investigations yet. Create one above or click **Load Demo Case** to generate a real scored timeline.")
        return

    inv_options = {f"{i['name']} ({i['event_count']} events)": i["investigation_id"] for i in investigations}
    labels = list(inv_options.keys())
    default_idx = 0
    if "selected_inv_id" in st.session_state:
        for idx, lbl in enumerate(labels):
            if inv_options[lbl] == st.session_state["selected_inv_id"]:
                default_idx = idx
                break

    col_sel, col_del = st.columns([4, 1])
    chosen = col_sel.selectbox("Select Investigation", labels, index=default_idx)
    active_id = inv_options[chosen]
    st.session_state["selected_inv_id"] = active_id
    if col_del.button("Delete Case", width="stretch"):
        delete_investigation(active_id)
        st.session_state.pop("selected_inv_id", None)
        st.rerun()

    active_inv = get_investigation(active_id)
    if not active_inv:
        return

    with st.expander("📝 Add Communication Event", expanded=len(active_inv.get("events", [])) == 0):
        with st.form("add_event_form"):
            ec1, ec2 = st.columns(2)
            ev_type = ec1.selectbox("Event Type", EVENT_TYPES)
            ev_label = ec2.text_input("Short Label", placeholder="e.g., Recruiter Telegram Redirect")
            ev_title = st.text_input("Subject / Job Title (optional)")
            ev_content = st.text_area("Event Content", height=110)
            ev_email = st.text_input("Contact Email (optional)")
            if st.form_submit_button("Score & Add Event", type="primary"):
                if ev_content.strip() or ev_title.strip():
                    ev = add_event(
                        active_id,
                        event_type=ev_type,
                        label=ev_label or ev_type,
                        content={"title": ev_title, "description": ev_content, "contact_email": ev_email},
                    )
                    _record_activity(
                        module="Evidence Timeline",
                        title=ev["label"],
                        risk_score=ev["hybrid_risk_score"],
                        risk_category=ev["risk_category"],
                        classification=ev_type,
                        alert_triggered=ev["risk_category"] in ("High", "Critical"),
                    )
                    st.success("Event scored and saved.")
                    st.rerun()
                else:
                    st.warning("Please enter event content.")

    summary = summarize_timeline(active_inv)
    if summary["event_count"] == 0:
        st.info("No events logged yet. Add an event above to plot risk progression.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Events Logged", str(summary["event_count"]))
    k2.metric("Starting Risk", f"{summary['start_risk']:.1f} / 100")
    k3.metric("Latest Risk", f"{summary['latest_risk']:.1f} / 100", f"{summary['net_change']:+.1f} net", delta_color="inverse")
    esc = summary["largest_escalation_event"]
    k4.metric(
        "Largest Escalation",
        f"{esc['risk_delta']:+.1f} pts" if esc else "None",
        esc["label"] if esc else "No increase",
        delta_color="inverse" if esc else "off",
    )

    if esc:
        st.error(
            f"🔺 **Largest Escalation — Step {esc['step']}: {esc['label']}** ({esc['event_type']}) "
            f"increased risk by **+{esc['risk_delta']:.1f} pts** (**{esc['from_score']:.1f}** → "
            f"**{esc['hybrid_risk_score']:.1f} / 100**, {esc['risk_category']})."
        )

    ev_df = pd.DataFrame(summary["events"])
    fig_tl = go.Figure()
    fig_tl.add_trace(
        go.Scatter(
            x=ev_df["step"],
            y=ev_df["hybrid_risk_score"],
            mode="lines+markers+text",
            name="Hybrid Risk Score",
            text=[f"{v:.1f}" for v in ev_df["hybrid_risk_score"]],
            textposition="top center",
            line=dict(color=ACCENT_BLUE, width=3),
            marker=dict(size=12, color=[RISK_COLORS.get(c, ACCENT_BLUE) for c in ev_df["risk_category"]]),
            hovertext=[
                f"Step {r['step']}: {r['label']}<br>{r['event_type']}<br>Score: {r['hybrid_risk_score']:.1f} ({r['risk_delta']:+.1f})"
                for r in summary["events"]
            ],
            hoverinfo="text",
        )
    )
    if esc:
        fig_tl.add_trace(
            go.Scatter(
                x=[esc["step"]],
                y=[esc["hybrid_risk_score"]],
                mode="markers",
                name="Largest Escalation",
                marker=dict(size=20, color="rgba(0,0,0,0)", line=dict(color="#ef4444", width=3)),
            )
        )
    fig_tl.add_hrect(y0=0, y1=34, fillcolor="#22c55e", opacity=0.08, line_width=0)
    fig_tl.add_hrect(y0=34, y1=59, fillcolor="#eab308", opacity=0.08, line_width=0)
    fig_tl.add_hrect(y0=59, y1=79, fillcolor="#f97316", opacity=0.08, line_width=0)
    fig_tl.add_hrect(y0=79, y1=100, fillcolor="#ef4444", opacity=0.10, line_width=0)
    fig_tl.update_layout(
        xaxis=dict(title="Chronological Step", dtick=1),
        yaxis=dict(title="Hybrid Risk Score (0–100)", range=[0, 110]),
    )
    _dark_plotly_layout(fig_tl, height=340, title="Risk Score Progression Over Time")
    st.plotly_chart(fig_tl, width="stretch")

    st.markdown('<div class="rg-section-title">Chronological Event History</div>', unsafe_allow_html=True)
    for ev in summary["events"]:
        is_esc = esc is not None and ev["event_id"] == esc["event_id"]
        border = "#ef4444" if is_esc else RISK_COLORS.get(ev["risk_category"], ACCENT_BLUE)
        badge = " · ⭐ LARGEST ESCALATION" if is_esc else ""
        rules_str = ", ".join(r["category"] for r in ev.get("triggered_rules", [])) or "None"
        delta_str = f"{ev['risk_delta']:+.1f} pts" if ev["step"] > 1 else "Baseline"
        st.markdown(
            f"""
            <div class="rg-card" style="border-left:5px solid {border};">
                <div style="font-weight:700; color:#f8fafc;">
                    Step {ev['step']}: {ev['label']}
                    <span style="color:{TEXT_MUTED}; font-weight:400;">({ev['event_type']})</span>
                    <span style="float:right; color:{border};">{ev['hybrid_risk_score']:.1f} / 100 · {ev['risk_category']} ({delta_str})</span>
                </div>
                <div style="font-size:0.78rem; color:{TEXT_MUTED}; margin-top:2px;">{ev['timestamp']}{badge}</div>
                <div style="font-size:0.87rem; color:{TEXT_MAIN}; margin-top:5px;">{ev['content_preview']}</div>
                <div style="font-size:0.8rem; color:#93c5fd; margin-top:5px;">
                    <strong>ML:</strong> {ev['ml_risk_score']:.1f} · <strong>Rule:</strong> {ev['rule_risk_score']:.1f} · <strong>Rules:</strong> {rules_str}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page 6: Model Performance
# ---------------------------------------------------------------------------
def render_performance_page() -> None:
    st.markdown("## 📊 Model Performance")
    metrics = load_metrics()
    if not metrics:
        st.warning("Model metrics not found. Run `python src/train_model.py` first.")
        return

    if metrics.get("is_synthetic"):
        st.warning(
            f"Dataset: **{metrics['dataset_source']}** (`{metrics['dataset_path']}`). "
            "Do NOT report synthetic fallback metrics as real EMSCAD results."
        )
    else:
        st.success(
            f"Dataset: **{metrics['dataset_source']}** — **{metrics['total_samples']:,}** total postings "
            f"({metrics['legitimate_count']:,} genuine, {metrics['fraudulent_count']:,} fraudulent) · "
            f"Train: **{metrics['train_samples']:,}** · Test: **{metrics['test_samples']:,}**"
        )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    c2.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
    c3.metric("Recall", f"{metrics['recall'] * 100:.2f}%")
    c4.metric("F1-Score", f"{metrics['f1_score'] * 100:.2f}%")
    c5.metric("ROC-AUC", f"{metrics['roc_auc'] * 100:.2f}%")

    left_cm, right_feat = st.columns(2)
    with left_cm:
        st.plotly_chart(build_confusion_matrix_chart(metrics["confusion_matrix"]), width="stretch")
    with right_feat:
        feats_df = pd.DataFrame(metrics.get("top_global_fraud_features", [])[:12])
        if not feats_df.empty:
            fig_g = px.bar(
                feats_df.iloc[::-1],
                x="weight",
                y="feature",
                orientation="h",
                color="weight",
                color_continuous_scale="Blues",
                labels={"weight": "Logistic Regression Weight", "feature": "TF-IDF Term"},
            )
            fig_g.update_layout(coloraxis_showscale=False)
            _dark_plotly_layout(fig_g, height=340, title="Top Global Fraud-Associated TF-IDF Terms")
            st.plotly_chart(fig_g, width="stretch")

    st.markdown('<div class="rg-section-title">Classification Report (Test Set)</div>', unsafe_allow_html=True)
    report_df = compute_classification_report_df()
    st.dataframe(report_df, width="stretch", hide_index=True)

    with st.expander("Training Dataset & Model Configuration"):
        st.json(
            {
                "dataset_source": metrics["dataset_source"],
                "dataset_path": metrics["dataset_path"],
                "total_samples": metrics["total_samples"],
                "legitimate_count": metrics["legitimate_count"],
                "fraudulent_count": metrics["fraudulent_count"],
                "model_config": metrics["model_config"],
                "trained_at_utc": metrics.get("trained_at_utc", "N/A"),
            }
        )


# ---------------------------------------------------------------------------
# Sidebar & Router
# ---------------------------------------------------------------------------
def main() -> None:
    if not ensure_artifacts_ready():
        return

    load_artifacts()

    st.session_state.setdefault("nav_page", "Dashboard")
    st.session_state.setdefault("nav_radio", "Dashboard")

    with st.sidebar:
        st.markdown("## 🛡️ RecruitGuard AI")
        st.caption("Recruitment Fraud Detection & Monitoring")
        st.divider()

        page = st.radio(
            "Navigation",
            NAV_PAGES,
            key="nav_radio",
        )
        st.session_state["nav_page"] = page

        st.divider()
        st.markdown("### ⚡ Quick Demo Scenarios")
        st.caption("Runs live ML + rule scoring:")
        st.button("1. Genuine Job Ad", key="sb_demo_1", width="stretch", on_click=_apply_demo_scenario, args=("demo_genuine",))
        st.button("2. Fraud Ad (Fees + Telegram)", key="sb_demo_2", width="stretch", on_click=_apply_demo_scenario, args=("demo_fraud_telegram",))
        st.button("3. Drift: Genuine → Payment", key="sb_demo_3", width="stretch", on_click=_apply_demo_scenario, args=("demo_drift",))

        st.divider()
        st.caption("Hybrid Engine: **70% ML + 30% Rules**")
        st.caption("Risk: 0–34 Low · 35–59 Med · 60–79 High · 80–100 Crit")

    if page == "Dashboard":
        render_dashboard_page()
    elif page == "Job Fraud Analyzer":
        render_analyzer_page()
    elif page == "Conversation Drift Detector":
        render_drift_page()
    elif page == "Listing Mutation Detector":
        render_mutation_page()
    elif page == "Evidence Timeline":
        render_timeline_page()
    elif page == "Model Performance":
        render_performance_page()


if __name__ == "__main__":
    main()
