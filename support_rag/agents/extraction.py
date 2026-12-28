"""Extraction agent: pulls structured fields out of a ticket so downstream systems (CRM, routing,
dashboards) get them without a human reading the text."""
from __future__ import annotations

import re

PATTERNS = {
    "emails": re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    "error_codes": re.compile(r"\b[A-Z]{2,6}-\d{2,4}\b|\bHTTP\s?[45]\d\d\b|\b[45]\d\d (?:error|too many requests)\b", re.I),
    "invoice_ids": re.compile(r"\bINV-?\d{4,}\b", re.I),
    "order_ids": re.compile(r"\b(?:order|ticket)\s*#?\s*(\d{4,})\b", re.I),
    "transaction_ids": re.compile(r"\b(?:txn|ch|pi)_[A-Za-z0-9]{6,}\b"),
}
URGENT_CUES = re.compile(r"\b(urgent|asap|outage|down for|emergency|critical|data loss|all users)\b", re.I)
PRODUCTS = {"desktop app": "desktop", "mobile app": "mobile", "api": "api", "webhook": "webhooks",
            "sso": "sso", "dashboard": "dashboards", "jira": "integrations", "slack": "integrations"}


def extract(text: str) -> dict:
    out: dict = {}
    for name, pattern in PATTERNS.items():
        found = pattern.findall(text)
        out[name] = sorted({f if isinstance(f, str) else f[0] for f in found})
    lowered = text.lower()
    out["products"] = sorted({v for k, v in PRODUCTS.items() if re.search(rf"\b{re.escape(k)}\b", lowered)})
    out["urgent_cues"] = sorted({m.lower() for m in URGENT_CUES.findall(text)})
    return out
