"""Rule-based recruitment fraud detectors for RecruitGuard AI."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Pattern, Tuple

# Common legitimate personal email providers.
# Per project rules, using Gmail (or similar standard providers) MUST NOT
# by itself flag a job posting as fraudulent.
STANDARD_PERSONAL_EMAIL_DOMAINS = {
    "gmail.com",
    "googlemail.com",
    "outlook.com",
    "hotmail.com",
    "live.com",
    "yahoo.com",
    "icloud.com",
    "proton.me",
    "protonmail.com",
    "aol.com",
}

DISPOSABLE_EMAIL_DOMAINS = {
    "mailinator.com",
    "guerrillamail.com",
    "tempmail.com",
    "temp-mail.org",
    "yopmail.com",
    "10minutemail.com",
    "sharklasers.com",
    "trashmail.com",
    "fakeinbox.com",
    "throwawaymail.com",
    "getnada.com",
    "maildrop.cc",
    "dispostable.com",
    "mintemail.com",
    "moakt.com",
}

SUSPICIOUS_TLDS = {
    "xyz",
    "top",
    "click",
    "tk",
    "ml",
    "ga",
    "cf",
    "gq",
    "zip",
    "work",
    "loan",
    "cam",
    "buzz",
    "rest",
}

_EMAIL_RE = re.compile(r"\b([a-zA-Z0-9._%+\-]+)@([a-zA-Z0-9.\-]+\.[a-zA-Z]{2,})\b")

# Each entry: (rule_id, category, severity, points, compiled_pattern, explanation)
_TEXT_RULES: List[Tuple[str, str, str, int, Pattern[str], str]] = [
    (
        "FEE_REQUEST",
        "Registration / Application / Processing Fee",
        "critical",
        35,
        re.compile(
            r"\b("
            r"(?:registration|application|processing|onboarding|training|joining|"
            r"interview|verification|background[\s\-]?check|documentation|exam|"
            r"seat[\s\-]?booking|starter[\s\-]?kit)\s+(?:fee|fees|charge|charges|payment)"
            r"|pay\s+(?:a\s+|an\s+|the\s+|small\s+|nominal\s+)?(?:fee|charge|processing\s+cost)"
            r"|refundable\s+fee"
            r"|non[\s\-]?refundable\s+fee"
            r"|fee\s+(?:is\s+)?required\s+(?:to|for|before)"
            r")\b",
            re.IGNORECASE,
        ),
        "Asks candidates to pay a registration, application, processing, or onboarding fee.",
    ),
    (
        "SECURITY_DEPOSIT",
        "Security Deposit",
        "critical",
        35,
        re.compile(
            r"\b("
            r"security\s+deposit"
            r"|refundable\s+deposit"
            r"|caution\s+deposit"
            r"|equipment\s+deposit"
            r"|laptop\s+deposit"
            r"|upfront\s+deposit"
            r"|deposit\s+(?:is\s+)?(?:required|needed|mandatory)"
            r"|pay\s+(?:a\s+|the\s+)?deposit"
            r")\b",
            re.IGNORECASE,
        ),
        "Requests a security, equipment, or refundable deposit before or during hiring.",
    ),
    (
        "PAYMENT_WIRE_TRANSFER",
        "Payment or Wire Transfer Request",
        "critical",
        35,
        re.compile(
            r"\b("
            r"wire\s+transfer"
            r"|western\s+union"
            r"|moneygram"
            r"|gift\s+cards?"
            r"|itunes\s+card"
            r"|google\s+play\s+card"
            r"|bitcoin|btc|usdt|ethereum|crypto(?:currency)?\s+payment"
            r"|zelle|cash\s*app|venmo"
            r"|advance\s+payment"
            r"|upfront\s+payment"
            r"|transfer\s+(?:money|funds|amount)\s+(?:to|before|for)"
            r"|send\s+(?:money|payment|funds|cash)"
            r"|purchase\s+(?:equipment|software|check|cheque)\s+from\s+our\s+vendor"
            r"|cash\s+(?:a\s+|the\s+)?check\s+and\s+(?:send|wire|transfer)"
            r"|upi\s+(?:transfer|payment)"
            r")\b",
            re.IGNORECASE,
        ),
        "Mentions wire transfers, gift cards, crypto, or advance payments—common recruitment scam mechanisms.",
    ),
    (
        "MESSAGING_REDIRECT",
        "WhatsApp / Telegram Redirection",
        "high",
        25,
        re.compile(
            r"\b("
            r"whats\s*app|wa\.me/\d+|telegram|t\.me/[a-zA-Z0-9_]+"
            r"|(?:contact|message|dm|text|reach|ping|apply|interview)\s+"
            r"(?:us\s+|me\s+|hr\s+|recruiter\s+)?(?:on|via|through)\s+(?:whats\s*app|telegram|signal)"
            r"|join\s+(?:our\s+)?(?:whats\s*app|telegram)\s+(?:group|channel)"
            r")\b",
            re.IGNORECASE,
        ),
        "Redirects applicants to external messaging apps (WhatsApp/Telegram) for hiring or interviews.",
    ),
    (
        "BANKING_INFO_REQUEST",
        "Sensitive Banking / Identity Info Request",
        "critical",
        35,
        re.compile(
            r"\b("
            r"bank\s+account\s+(?:number|details?|info(?:rmation)?)"
            r"|account\s+and\s+routing\s+number"
            r"|routing\s+number"
            r"|swift\s+code|iban\s+number"
            r"|credit\s+card\s+(?:number|details?|info(?:rmation)?)"
            r"|debit\s+card\s+(?:number|details?|info(?:rmation)?)"
            r"|cvv|atm\s+pin|card\s+pin"
            r"|online\s+banking\s+(?:login|password|credentials)"
            r"|net\s*banking\s+(?:login|password|id)"
            r"|share\s+(?:your\s+)?otp"
            r"|send\s+(?:your\s+)?(?:bank|ssn|social\s+security|aadhaar|pan\s+card|passport)"
            r"|social\s+security\s+number\s+(?:required|for\s+application|before\s+interview)"
            r")\b",
            re.IGNORECASE,
        ),
        "Asks applicants to share sensitive banking details, card info, OTPs, or government IDs prematurely.",
    ),
    (
        "UNREALISTIC_SALARY",
        "Unrealistic Salary Promise",
        "high",
        25,
        re.compile(
            r"("
            r"(?:earn|make|get\s+paid|salary(?:\s+of)?|pay(?:ing)?)\s*(?:up\s+to\s+|over\s+|guaranteed\s+)?\$?\s*(?:[3-9]\d{2}|[1-9]\d{3,})\+?\s*(?:/|\s+per\s+|\s+a\s+|\s+every\s+)?(?:day|daily)"
            r"|(?:earn|make|get\s+paid|salary(?:\s+of)?|pay(?:ing)?)\s*(?:up\s+to\s+|over\s+|guaranteed\s+)?\$\s*(?:[2-9]\d{3}|[1-9]\d{4,})\+?\s*(?:/|\s+per\s+|\s+a\s+|\s+every\s+)?(?:week|weekly)"
            r"|(?:earn|make|get\s+paid)\s*(?:up\s+to\s+|over\s+)?\$\s*(?:[1-9]\d{2}|[1-9]\d{3})\+?\s*(?:/|\s+per\s+|\s+an?\s+)?(?:hour|hr)"
            r"|(?:earn|make|get\s+paid|salary(?:\s+of)?)\s*(?:up\s+to\s+|over\s+)?(?:₹|rs\.?|inr)\s*(?:[1-9]\d{4,}|[5-9]\d{3})\+?\s*(?:/|\s+per\s+|\s+a\s+)?(?:day|daily|week|weekly)"
            r"|\bguaranteed\s+(?:income|earnings?|salary|profit|returns?)\b"
            r"|\bunlimited\s+(?:earning\s+potential|income|money)\b"
            r"|\bget\s+rich\s+quick\b"
            r"|\beasy\s+money\b"
            r"|\bno\s+experience\s+(?:required|needed)\b.{0,80}(?:\$\s*[3-9]\d{2,}|\$\s*[1-9],\d{3}|high\s+pay|instant\s+pay|daily\s+pay)"
            r"|\bwork\s+(?:only\s+)?[1-3]\s*(?:hrs?|hours?)\s*(?:/|\s+per\s+|\s+a\s+)?day\b.{0,60}(?:\$\s*[2-9]\d{2,}|\$\s*[1-9],\d{3}|₹\s*\d{4,})"
            r")",
            re.IGNORECASE,
        ),
        "Promises unusually high daily/weekly pay, guaranteed income, or huge returns for minimal effort.",
    ),
]

_DECEPTIVE_BRAND_RE = re.compile(
    r"\b(?:google|amazon|microsoft|apple|meta|netflix|infosys|tcs|wipro|accenture|ibm|oracle|deloitte|paypal)\b",
    re.IGNORECASE,
)


def _check_email_domains(text: str, contact_email: str = "") -> Tuple[List[Dict[str, Any]], List[str]]:
    """Inspect email addresses for disposable/suspicious domains without penalizing Gmail."""
    combined = f"{text}\n{contact_email}".strip()
    matches = _EMAIL_RE.findall(combined)
    if not matches:
        return [], []

    triggered: List[Dict[str, Any]] = []
    notes: List[str] = []
    seen_domains = set()

    for local_part, raw_domain in matches:
        domain = raw_domain.lower().strip(".")
        if domain in seen_domains:
            continue
        seen_domains.add(domain)

        # Explicitly do NOT penalize Gmail or other standard personal email providers.
        if domain in STANDARD_PERSONAL_EMAIL_DOMAINS:
            if domain in {"gmail.com", "googlemail.com"}:
                notes.append(
                    f"Contact uses `{local_part}@{domain}` — standard Gmail addresses are NOT classified as fraudulent on their own."
                )
            else:
                notes.append(
                    f"Contact uses `{local_part}@{domain}` — personal email domains are NOT penalized on their own."
                )
            continue

        tld = domain.rsplit(".", 1)[-1]
        reasons: List[str] = []

        if domain in DISPOSABLE_EMAIL_DOMAINS:
            reasons.append("disposable/temporary email service")
        if tld in SUSPICIOUS_TLDS:
            reasons.append(f"high-risk TLD (.{tld})")

        # Lookalike domain impersonating a major company (e.g., hr-google-careers.com)
        labels = domain.split(".")
        sld = labels[-2] if len(labels) >= 2 else domain
        if _DECEPTIVE_BRAND_RE.search(sld) and (
            "-" in sld
            or any(kw in sld.lower() for kw in ("career", "careers", "hr", "hire", "hiring", "jobs", "recruit"))
        ):
            reasons.append("potential brand-impersonation lookalike domain")

        # Excessive numeric/hyphen pattern typical of throwaway recruiting domains
        if sld.count("-") >= 2 and any(ch.isdigit() for ch in sld):
            reasons.append("hyphenated numeric throwaway-style domain")

        if reasons:
            triggered.append(
                {
                    "rule_id": "SUSPICIOUS_EMAIL_DOMAIN",
                    "category": "Suspicious Email Domain",
                    "severity": "high",
                    "points": 25,
                    "matched_text": f"{local_part}@{domain}",
                    "explanation": f"Detected suspicious email domain ({'; '.join(reasons)}).",
                }
            )

    return triggered, notes


def evaluate_rules(
    text: str,
    contact_email: str = "",
    salary_range: str = "",
) -> Dict[str, Any]:
    """Run all heuristic recruitment fraud detectors and return a 0-100 rule risk score."""
    full_text = "\n".join(part for part in (text, contact_email, salary_range) if part).strip()
    triggered: List[Dict[str, Any]] = []

    for rule_id, category, severity, points, pattern, explanation in _TEXT_RULES:
        match = pattern.search(full_text)
        if match:
            snippet = match.group(0).strip()
            if len(snippet) > 120:
                snippet = snippet[:117] + "..."
            triggered.append(
                {
                    "rule_id": rule_id,
                    "category": category,
                    "severity": severity,
                    "points": points,
                    "matched_text": snippet,
                    "explanation": explanation,
                }
            )

    email_triggers, info_notes = _check_email_domains(full_text, contact_email=contact_email)
    triggered.extend(email_triggers)

    raw_score = sum(rule["points"] for rule in triggered)
    rule_risk_score = float(min(100, raw_score))

    return {
        "rule_risk_score": round(rule_risk_score, 2),
        "triggered_rules": triggered,
        "triggered_count": len(triggered),
        "informational_notes": info_notes,
    }
