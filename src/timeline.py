"""Recruitment Fraud Evidence Timeline backed by a local JSON store."""

from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.risk_engine import ARTIFACTS_DIR, analyze_job_posting

DEFAULT_TIMELINE_PATH = ARTIFACTS_DIR / "evidence_timeline.json"

EVENT_TYPES = [
    "Original Job Posting",
    "Recruiter Message",
    "Updated Job Advertisement",
]


def _load_store(store_path: Path = DEFAULT_TIMELINE_PATH) -> Dict[str, Any]:
    if not store_path.exists():
        return {"investigations": {}}
    with open(store_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if "investigations" not in data or not isinstance(data["investigations"], dict):
        return {"investigations": {}}
    return data


def _save_store(store: Dict[str, Any], store_path: Path = DEFAULT_TIMELINE_PATH) -> None:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    with open(store_path, "w", encoding="utf-8") as fh:
        json.dump(store, fh, indent=2)


def list_investigations(store_path: Path = DEFAULT_TIMELINE_PATH) -> List[Dict[str, Any]]:
    """Return metadata summaries of all stored investigations."""
    store = _load_store(store_path)
    items = []
    for inv in store["investigations"].values():
        items.append(
            {
                "investigation_id": inv["investigation_id"],
                "name": inv["name"],
                "description": inv.get("description", ""),
                "created_at": inv["created_at"],
                "event_count": len(inv.get("events", [])),
            }
        )
    items.sort(key=lambda x: x["created_at"], reverse=True)
    return items


def create_investigation(
    name: str,
    description: str = "",
    store_path: Path = DEFAULT_TIMELINE_PATH,
) -> Dict[str, Any]:
    """Create and persist a new fraud evidence investigation."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Investigation name cannot be empty.")
    inv_id = uuid.uuid4().hex[:10]
    inv = {
        "investigation_id": inv_id,
        "name": clean_name,
        "description": description.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "events": [],
    }
    store = _load_store(store_path)
    store["investigations"][inv_id] = inv
    _save_store(store, store_path)
    return inv


def get_investigation(
    investigation_id: str,
    store_path: Path = DEFAULT_TIMELINE_PATH,
) -> Optional[Dict[str, Any]]:
    store = _load_store(store_path)
    return store["investigations"].get(investigation_id)


def delete_investigation(
    investigation_id: str,
    store_path: Path = DEFAULT_TIMELINE_PATH,
) -> bool:
    store = _load_store(store_path)
    if investigation_id in store["investigations"]:
        del store["investigations"][investigation_id]
        _save_store(store, store_path)
        return True
    return False


def add_event(
    investigation_id: str,
    event_type: str,
    label: str,
    content: Union[Dict[str, Any], str],
    timestamp_iso: Optional[str] = None,
    store_path: Path = DEFAULT_TIMELINE_PATH,
) -> Dict[str, Any]:
    """Score an event using the real RecruitGuard risk engine and append it chronologically."""
    store = _load_store(store_path)
    if investigation_id not in store["investigations"]:
        raise KeyError(f"Investigation '{investigation_id}' not found.")

    if event_type not in EVENT_TYPES:
        raise ValueError(f"Invalid event_type '{event_type}'. Expected one of {EVENT_TYPES}.")

    analysis = analyze_job_posting(content)
    ts = timestamp_iso or datetime.now(timezone.utc).isoformat()

    if isinstance(content, dict):
        preview = " | ".join(
            str(content.get(k, "")).strip()
            for k in ("title", "description", "contact_email")
            if str(content.get(k, "")).strip()
        )
    else:
        preview = str(content).strip()
    if len(preview) > 220:
        preview = preview[:217] + "..."

    event = {
        "event_id": uuid.uuid4().hex[:8],
        "timestamp": ts,
        "event_type": event_type,
        "label": label.strip() or event_type,
        "content_preview": preview,
        "fraud_probability": analysis["fraud_probability"],
        "ml_risk_score": analysis["ml_risk_score"],
        "rule_risk_score": analysis["rule_risk_score"],
        "hybrid_risk_score": analysis["hybrid_risk_score"],
        "risk_category": analysis["risk_category"],
        "triggered_rules": analysis["triggered_rules"],
        "top_fraud_features": analysis["top_fraud_features"],
    }

    inv = store["investigations"][investigation_id]
    inv["events"].append(event)
    inv["events"].sort(key=lambda e: e["timestamp"])
    _save_store(store, store_path)
    return event


def summarize_timeline(investigation: Dict[str, Any]) -> Dict[str, Any]:
    """Compute chronological deltas and highlight the largest risk escalation event."""
    events = sorted(investigation.get("events", []), key=lambda e: e["timestamp"])
    enriched: List[Dict[str, Any]] = []
    largest_escalation: Optional[Dict[str, Any]] = None
    peak_event: Optional[Dict[str, Any]] = None

    prev_score: Optional[float] = None
    for step, ev in enumerate(events, start=1):
        score = float(ev["hybrid_risk_score"])
        delta = round(score - prev_score, 2) if prev_score is not None else 0.0
        row = dict(ev)
        row["step"] = step
        row["risk_delta"] = delta
        enriched.append(row)

        if step > 1 and delta > 0:
            if largest_escalation is None or delta > largest_escalation["risk_delta"]:
                largest_escalation = dict(row)
                largest_escalation["from_score"] = prev_score

        if peak_event is None or score > float(peak_event["hybrid_risk_score"]):
            peak_event = dict(row)

        prev_score = score

    start_risk = float(enriched[0]["hybrid_risk_score"]) if enriched else 0.0
    latest_risk = float(enriched[-1]["hybrid_risk_score"]) if enriched else 0.0
    net_change = round(latest_risk - start_risk, 2) if enriched else 0.0

    return {
        "events": enriched,
        "event_count": len(enriched),
        "start_risk": start_risk,
        "latest_risk": latest_risk,
        "net_change": net_change,
        "peak_event": peak_event,
        "largest_escalation_event": largest_escalation,
    }


def seed_sample_investigation(store_path: Path = DEFAULT_TIMELINE_PATH) -> Dict[str, Any]:
    """Create a realistic sample investigation scored dynamically by the real risk engine."""
    inv = create_investigation(
        name="Case Study: Remote Operations Coordinator",
        description="Demonstrates progressive escalation from a normal listing to advance-fee demands.",
        store_path=store_path,
    )
    inv_id = inv["investigation_id"]

    add_event(
        inv_id,
        event_type="Original Job Posting",
        label="Initial Career Board Posting",
        content={
            "title": "Operations Coordinator",
            "company_profile": (
                "Crestline Logistics manages regional freight coordination and warehouse analytics."
            ),
            "description": (
                "Maintain shipment schedules, coordinate vendor deliveries, and prepare weekly "
                "operational spreadsheets."
            ),
            "requirements": "1+ year logistics or admin experience, Excel, clear communication.",
            "benefits": "Health insurance, 401(k) match, paid vacation, hybrid schedule.",
            "contact_email": "careers@crestlinelogistics.example",
            "salary_range": "$50,000 - $56,000 / year",
        },
        timestamp_iso="2026-12-20T09:00:00+00:00",
        store_path=store_path,
    )
    add_event(
        inv_id,
        event_type="Recruiter Message",
        label="Initial Screening Email",
        content=(
            "Thank you for applying to the Operations Coordinator position at Crestline Logistics. "
            "Please share two times this week for a 20-minute introductory phone call."
        ),
        timestamp_iso="2026-12-21T11:30:00+00:00",
        store_path=store_path,
    )
    add_event(
        inv_id,
        event_type="Recruiter Message",
        label="Channel Shift to Telegram",
        content=(
            "Due to high volume, our hiring team moved interviews to Telegram @crestline_hr_fast. "
            "Please message us there today to confirm your slot."
        ),
        timestamp_iso="2026-12-22T14:15:00+00:00",
        store_path=store_path,
    )
    add_event(
        inv_id,
        event_type="Updated Job Advertisement",
        label="Revised Offer with Fee & Wire Transfer",
        content={
            "title": "Urgent Remote Operations & Payroll Clerk",
            "company_profile": "Fast Track Crestline Hiring Desk.",
            "description": (
                "Earn $500 per day working 2 hours daily! Before starting, pay a refundable "
                "registration fee of $85 and a security deposit via wire transfer or Western Union. "
                "Send your bank account number and routing number to payroll.crestline@gmail.com "
                "and confirm on Telegram."
            ),
            "requirements": "No experience required. Immediate start.",
            "benefits": "Guaranteed income, unlimited earning potential.",
            "contact_email": "payroll.crestline@gmail.com",
            "salary_range": "$500 / day",
        },
        timestamp_iso="2026-12-23T16:45:00+00:00",
        store_path=store_path,
    )

    return get_investigation(inv_id, store_path=store_path) or inv
