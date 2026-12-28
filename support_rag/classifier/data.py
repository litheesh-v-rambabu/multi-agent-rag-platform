"""Synthetic labelled support tickets for training and evaluating the triage classifier.

The tickets are generated from templates with a fixed seed so every run, and CI, sees the
same data. Replace ``load_tickets`` with your own labelled export (JSONL with ``text``,
``category`` and ``priority``) for real use."""
from __future__ import annotations

import json
import random
from pathlib import Path

CATEGORIES = ("billing", "account", "technical", "general")
PRIORITIES = ("urgent", "high", "normal", "low")

_ISSUES = {
    "billing": [
        "I was charged twice for {plan} this month", "my invoice shows the wrong company address",
        "the card payment for our {plan} subscription failed", "can I get a refund for the annual plan",
        "how do I download last month's invoice", "we need to change the billing contact to finance",
        "the prorated charge after upgrading to {plan} looks wrong", "please add our VAT number to invoices",
        "our workspace went read-only because a payment failed", "why did my bill go up this cycle",
    ],
    "account": [
        "I can't reset my password, the link expired", "my account is locked after too many attempts",
        "SSO sign in fails with SAML-403 for {team}", "I lost my phone and can't pass two-factor login",
        "how do I invite {team} to the workspace", "the mobile app keeps logging me out",
        "please delete the old workspace for {team}", "I get signed out after a few minutes",
        "new hires from {team} can't join through Okta", "how do I transfer workspace ownership",
    ],
    "technical": [
        "the desktop app crashes on startup after the update", "the API returns 429 too many requests",
        "webhooks to our endpoint are failing", "the dashboard takes forever to load for {team}",
        "file upload fails with UPLOAD-413", "search is not finding tickets created today",
        "the Jira integration shows token revoked", "data export has been running for two days",
        "we get a 500 error when creating tickets through the API", "automation rules stopped firing",
    ],
    "general": [
        "how do I set up notification digests", "can we translate help center articles",
        "what does each ticket priority mean", "how long do you keep closed tickets",
        "where can I see the status page", "how do I add a custom dropdown field",
        "can I schedule a knowledge base article", "what languages does the product support",
        "where is your data processing agreement", "how do I change my interface language",
    ],
}
_PRIORITY_CUES = {
    "urgent": ["URGENT: production is down for all {n} users", "this is blocking our whole company right now",
               "critical outage, nobody can work", "emergency - customers are affected and data may be lost"],
    "high": ["this blocks my team and there is no workaround", "high priority, a core workflow is broken",
             "we need this fixed today, {n} agents are stuck", "it is breaking our main process"],
    "normal": ["there is a workaround but it is annoying", "it happens now and then for a few people",
               "please take a look when you can", "it is partly working"],
    "low": ["just a quick question, no rush", "not urgent, only curious", "a small suggestion for later",
            "whenever you have time"],
}
_PLANS = ["the Business plan", "Enterprise", "the monthly plan", "our annual plan"]
_TEAMS = ["the sales team", "our support agents", "the London office", "contractors", "the finance team"]
_OPENERS = ["Hi,", "Hello team,", "Hey,", "", "Good morning,"]


def generate_tickets(n: int = 640, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        category = CATEGORIES[i % len(CATEGORIES)]
        priority = PRIORITIES[(i // len(CATEGORIES)) % len(PRIORITIES)]
        issue_idx = rng.randrange(len(_ISSUES[category]))
        cue_idx = rng.randrange(len(_PRIORITY_CUES[priority]))
        issue = _ISSUES[category][issue_idx].format(plan=rng.choice(_PLANS), team=rng.choice(_TEAMS))
        cue = _PRIORITY_CUES[priority][cue_idx].format(n=rng.choice([40, 120, 300, 1200]))
        parts = [rng.choice(_OPENERS), issue + ".", cue[0].upper() + cue[1:] + "."]
        if rng.random() < 0.3:
            parts = [parts[0], parts[2], parts[1]]  # sometimes the urgency comes first
        out.append({"id": f"T{i:04d}", "text": " ".join(p for p in parts if p), "category": category,
                    "priority": priority, "template": f"{category}:{issue_idx}|{priority}:{cue_idx}"})
    rng.shuffle(out)
    return out


def train_test_split(tickets: list[dict], test_fraction: float = 0.25) -> tuple[list[dict], list[dict]]:
    """Hold out whole templates, not just rows: the test set uses issue phrasings and urgency
    cues the model never saw in training, so accuracy reflects generalisation rather than
    memorised wording. Tickets without template ids fall back to a stratified row split."""
    if all("template" in t for t in tickets):
        def held_out(t):
            issue, cue = t["template"].split("|")
            return int(issue.split(":")[1]) >= 8 or int(cue.split(":")[1]) >= 3
        return [t for t in tickets if not held_out(t)], [t for t in tickets if held_out(t)]
    by_label: dict[tuple[str, str], list[dict]] = {}
    for t in tickets:
        by_label.setdefault((t["category"], t["priority"]), []).append(t)
    train, test = [], []
    for group in by_label.values():
        cut = max(1, round(len(group) * test_fraction))
        test += group[:cut]
        train += group[cut:]
    return train, test


def load_tickets(path: str | Path | None = None) -> list[dict]:
    if path:
        return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return generate_tickets()
