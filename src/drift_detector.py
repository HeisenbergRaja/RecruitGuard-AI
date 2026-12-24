"""Bait-and-Switch Conversation Drift Detector for RecruitGuard AI."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detectors import STANDARD_PERSONAL_EMAIL_DOMAINS
from src.preprocessing import combine_raw_text
from src.risk_engine import analyze_job_posting

_EMAIL_RE = re.compile(r"\b([a-zA-Z0-9._%+\-]+)@([a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})\b")

_FRIENDLY_LABELS = {
    "FEE_REQUEST": "Registration / Processing Fee",
    "SECURITY_DEPOSIT": "Security Deposit",
    "PAYMENT_WIRE_TRANSFER": "Payment / Wire Transfer Demand",
    "MESSAGING_REDIRECT": "Telegram / WhatsApp Redirection",
    "BANKING_INFO_REQUEST": "Banking / Identity Info Request",
    "SUSPICIOUS_EMAIL_DOMAIN": "Suspicious Email Domain",
    "UNREALISTIC_SALARY": "Unrealistic Salary Promise",
}


def _to_raw_text(payload: Union[Dict[str, Any], str]) -> str:
    if isinstance(payload, str):
        return payload
    return combine_raw_text(payload)


def _extract_personal_emails(text: str) -> Set[str]:
    """Return lowercase email addresses belonging to standard personal/free providers."""
    found: Set[str] = set()
    for local_part, domain in _EMAIL_RE.findall(text or ""):
        dom_low = domain.lower().strip(".")
        if dom_low in STANDARD_PERSONAL_EMAIL_DOMAINS:
            found.add(f"{local_part.lower()}@{dom_low}")
    return found


def analyze_conversation_drift(
    original_posting: Union[Dict[str, Any], str],
    follow_up_message: Union[Dict[str, Any], str],
) -> Dict[str, Any]:
    """Independently score an original posting and recruiter follow-up to detect bait-and-switch drift.

    Triggers a BAIT-AND-SWITCH ESCALATION ALERT when:
      - original_risk < 35, AND
      - (follow_up_risk >= 60 OR risk_change >= 30)
    """
    original_analysis = analyze_job_posting(original_posting)
    follow_up_analysis = analyze_job_posting(follow_up_message)

    original_risk = float(original_analysis["hybrid_risk_score"])
    follow_up_risk = float(follow_up_analysis["hybrid_risk_score"])
    risk_change = round(follow_up_risk - original_risk, 2)

    alert_triggered = original_risk < 35.0 and (follow_up_risk >= 60.0 or risk_change >= 30.0)
    alert_title = "BAIT-AND-SWITCH ESCALATION ALERT" if alert_triggered else None

    # Compare triggered rules to isolate newly introduced suspicious elements
    orig_rule_ids = {r["rule_id"] for r in original_analysis["triggered_rules"]}
    new_rules = [
        r for r in follow_up_analysis["triggered_rules"] if r["rule_id"] not in orig_rule_ids
    ]

    # Compare personal email contacts introduced in the follow-up message
    orig_personal = _extract_personal_emails(_to_raw_text(original_posting))
    follow_personal = _extract_personal_emails(_to_raw_text(follow_up_message))
    new_personal_emails = sorted(follow_personal - orig_personal)

    newly_introduced_elements: List[Dict[str, Any]] = []
    for rule in new_rules:
        newly_introduced_elements.append(
            {
                "category": _FRIENDLY_LABELS.get(rule["rule_id"], rule["category"]),
                "rule_id": rule["rule_id"],
                "severity": rule["severity"],
                "matched_text": rule["matched_text"],
                "explanation": rule["explanation"],
            }
        )

    for email in new_personal_emails:
        newly_introduced_elements.append(
            {
                "category": "Personal Email Contact Introduced",
                "rule_id": "PERSONAL_EMAIL_SHIFT",
                "severity": "medium",
                "matched_text": email,
                "explanation": (
                    "A personal/free email address was introduced in the follow-up message "
                    "that did not appear in the original job posting. (Note: personal email "
                    "alone is not fraud, but shifting off-domain mid-process warrants caution.)"
                ),
            }
        )

    if alert_triggered:
        reasons = []
        if follow_up_risk >= 60.0:
            reasons.append(f"follow-up risk reached {follow_up_risk:.1f} (≥ 60)")
        if risk_change >= 30.0:
            reasons.append(f"risk surged by +{risk_change:.1f} points (≥ 30)")
        new_cats = [e["category"] for e in newly_introduced_elements]
        cat_text = (
            f" Newly introduced indicators: {', '.join(new_cats)}."
            if new_cats
            else ""
        )
        explanation = (
            f"The original posting appeared low risk ({original_risk:.1f} / 100, "
            f"{original_analysis['risk_category']}), but the recruiter's follow-up escalated "
            f"because {' and '.join(reasons)}.{cat_text}"
        )
    elif risk_change > 0:
        explanation = (
            f"Risk increased by +{risk_change:.1f} points (from {original_risk:.1f} to "
            f"{follow_up_risk:.1f}), but did not meet the Bait-and-Switch Escalation Alert "
            f"threshold (original < 35 and follow-up ≥ 60 or increase ≥ 30)."
        )
    elif risk_change < 0:
        explanation = (
            f"Risk decreased by {abs(risk_change):.1f} points (from {original_risk:.1f} to "
            f"{follow_up_risk:.1f}). No bait-and-switch escalation detected."
        )
    else:
        explanation = (
            f"Risk remained unchanged at {follow_up_risk:.1f} / 100. "
            "No bait-and-switch escalation detected."
        )

    return {
        "original_analysis": original_analysis,
        "follow_up_analysis": follow_up_analysis,
        "original_risk": original_risk,
        "follow_up_risk": follow_up_risk,
        "risk_change": risk_change,
        "alert_triggered": alert_triggered,
        "alert_title": alert_title,
        "new_rules": new_rules,
        "new_personal_emails": new_personal_emails,
        "newly_introduced_elements": newly_introduced_elements,
        "explanation": explanation,
    }


def get_drift_demo_samples() -> Dict[str, Dict[str, Any]]:
    """Sample inputs for live demonstration (scored dynamically by analyze_conversation_drift)."""
    return {
        "Classic Bait-and-Switch Scam": {
            "original_posting": {
                "title": "Backend Python Developer",
                "company_profile": (
                    "HarborTech Software builds cloud monitoring and analytics tools for "
                    "healthcare clinics and regional hospital networks across Europe and North America."
                ),
                "description": (
                    "Design and maintain REST APIs in FastAPI, optimize PostgreSQL queries, "
                    "write automated pytest suites, participate in peer code reviews, and "
                    "collaborate with frontend and DevOps engineers during two-week Agile sprints."
                ),
                "requirements": (
                    "2+ years Python development, SQL and PostgreSQL, Docker, Git, and strong "
                    "communication skills. Bachelor's degree in Computer Science or equivalent."
                ),
                "benefits": (
                    "Comprehensive medical and dental coverage, annual learning stipend, "
                    "paid parental leave, and flexible hybrid schedule."
                ),
                "contact_email": "talent@harbortech.example",
                "salary_range": "$95,000 - $115,000 / year",
            },
            "follow_up_message": (
                "Urgent update: Work from home as a data entry clerk and earn $500 per day typing "
                "simple online forms! No experience required. To finalize your spot today, message "
                "our hiring desk on Telegram @fast_cash_hr and email your bank account number and "
                "routing number to hiring.desk.2026@gmail.com. Pay a refundable registration fee "
                "of $95 and security deposit via Western Union or wire transfer to unlock payouts."
            ),
        },
        "Legitimate Interview Follow-Up": {
            "original_posting": {
                "title": "Backend Python Developer",
                "company_profile": (
                    "HarborTech Software builds cloud monitoring tools for healthcare clinics."
                ),
                "description": (
                    "Build REST APIs in FastAPI, write pytest suites, and collaborate with "
                    "frontend engineers during two-week sprints."
                ),
                "requirements": "2+ years Python, PostgreSQL, Docker, and Git.",
                "benefits": "Full health coverage, annual learning stipend, hybrid work.",
                "contact_email": "talent@harbortech.example",
                "salary_range": "$95,000 - $115,000 / year",
            },
            "follow_up_message": (
                "Hi, thanks for applying to our Backend Python Developer role! Our engineering "
                "manager would like to schedule a 45-minute technical interview next Tuesday. "
                "Please reply to talent@harbortech.example with two time slots that work for you."
            ),
        },
    }
