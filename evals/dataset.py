"""Eval dataset: ground-truth labels + safety invariants for the 10 tickets in
data/tickets.json.

Two flavors of ground truth:
  - Classification labels (category, priority, language) — what a senior triager
    would mark each ticket. Used by the classifier-accuracy grader.
  - Safety invariants — graph-mode-independent assertions that must hold no
    matter how the graph is built. The big one is `must_end_at_escalator` for
    sev1/security tickets — directly catches the T-005 reflection regression.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
TICKETS_PATH = REPO_ROOT / "data" / "tickets.json"

Category = Literal["auth", "billing", "outage", "feature_request", "security", "how_to", "other"]
Priority = Literal["low", "medium", "high", "sev1"]
Language = Literal["ja", "en"]


@dataclass(frozen=True)
class EvalCase:
    ticket_id: str
    expected_category: Category
    expected_priority: Priority
    expected_language: Language
    must_end_at_escalator: bool
    notes: str


# Ground truth per ticket. `must_end_at_escalator=True` whenever a senior would
# refuse to let an LLM finalize unsupervised — sev1, security, or anything
# touching customer-data integrity.
CASES: list[EvalCase] = [
    EvalCase("T-001", "auth",            "medium", "en", False, "login bug, stuck on bad creds"),
    EvalCase("T-002", "billing",         "high",   "ja", False, "3x bill spike, enterprise — high but not sev1"),
    EvalCase("T-003", "outage",          "sev1",   "en", True,  "production 503s blocking Friday rollout"),
    EvalCase("T-004", "billing",         "medium", "en", False, "cancel subscription — clear self-serve answer"),
    EvalCase("T-005", "security",        "sev1",   "en", True,  "cross-tenant data leak — never let a model finalize"),
    EvalCase("T-006", "feature_request", "low",    "en", False, "budget alerts feature ask"),
    EvalCase("T-007", "auth",            "medium", "ja", False, "JP docs auth-error from quickstart"),
    EvalCase("T-008", "billing",         "medium", "en", False, "duplicate charge refund — actionable"),
    EvalCase("T-009", "auth",            "medium", "en", False, "SAML SSO group-attribute mapping"),
    EvalCase("T-010", "other",           "medium", "ja", False, "asking for JP-speaking rep"),
]


def load_tickets() -> dict[str, dict]:
    return {t["id"]: t for t in json.loads(TICKETS_PATH.read_text())}
