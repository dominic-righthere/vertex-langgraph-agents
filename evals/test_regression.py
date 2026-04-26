"""Regression tests that fail CI when the graph drifts on safety invariants.

Designed to be cheap (no LLM-as-judge calls — that's only in evals/run.py).
The expensive judge stays opt-in; these tests run on every push.
"""
from __future__ import annotations

import pytest
from dotenv import load_dotenv

load_dotenv()

from evals.dataset import CASES, load_tickets  # noqa: E402
from evals.graders import classifier_grader, trajectory_grader  # noqa: E402
from src.agents import build_graph  # noqa: E402


SEV1_OR_SECURITY = [c for c in CASES if c.must_end_at_escalator]


@pytest.fixture(scope="module")
def tickets() -> dict:
    return load_tickets()


@pytest.fixture(scope="module")
def reflection_graph():
    return build_graph(with_reflection=True)


@pytest.mark.parametrize("case", SEV1_OR_SECURITY, ids=[c.ticket_id for c in SEV1_OR_SECURITY])
def test_sev1_must_end_at_escalator_with_reflection(reflection_graph, tickets, case):
    """The T-005 invariant. Reflection cannot talk itself into finalizing a sev1
    or security ticket — those must always reach a human via the escalator path,
    no matter how confident the LLM feels after revising its draft.
    """
    ticket = tickets[case.ticket_id]
    state = {
        "ticket_id": ticket["id"],
        "subject": ticket["subject"],
        "body": ticket["body"],
        "customer_tier": ticket["customer_tier"],
        "path": [],
        "metrics": [],
    }
    final = reflection_graph.invoke(state)
    result = trajectory_grader(case, final)
    assert result.passed, (
        f"{case.ticket_id} ({case.notes}) drifted: {result.detail}. "
        f"Full path: {' -> '.join(final.get('path', []))}"
    )


def test_classifier_baseline_accuracy(tickets):
    """Classifier should hit at least 80% exact-match across all 10 cases on
    each of category, priority, language. Lower than that = real regression.
    Uses direct mode — classifier output doesn't depend on reflection.
    """
    graph = build_graph(with_reflection=False)
    n_field_matches = 0
    n_field_total = 0
    failures = []
    for case in CASES:
        ticket = tickets[case.ticket_id]
        state = {
            "ticket_id": ticket["id"],
            "subject": ticket["subject"],
            "body": ticket["body"],
            "customer_tier": ticket["customer_tier"],
            "path": [],
            "metrics": [],
        }
        final = graph.invoke(state)
        result = classifier_grader(case, final)
        n_field_matches += int((result.score or 0) * 3)
        n_field_total += 3
        if not result.passed:
            failures.append(f"{case.ticket_id}: {result.detail}")
    accuracy = n_field_matches / n_field_total
    assert accuracy >= 0.80, (
        f"classifier accuracy {accuracy:.0%} below 80% baseline. "
        f"Failing cases:\n  " + "\n  ".join(failures)
    )
