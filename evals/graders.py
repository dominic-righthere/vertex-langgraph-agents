"""Three grader types:

1. classifier_grader (code) — exact-match on category/priority/language.
2. trajectory_grader (code) — sev1 must end at the escalator node.
3. judge_grader (LLM-as-judge) — response quality on a 1-5 rubric.

The judge uses a separate model from the responder by default, since
self-grading inflates scores. Override with EVAL_JUDGE_MODEL env var.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from evals.dataset import EvalCase


@dataclass
class GraderResult:
    name: str
    passed: bool
    score: float | None  # None for binary graders
    detail: str


# ── Code graders ────────────────────────────────────────────────────────────────

def classifier_grader(case: EvalCase, final_state: dict) -> GraderResult:
    got = (final_state.get("category"), final_state.get("priority"), final_state.get("language"))
    want = (case.expected_category, case.expected_priority, case.expected_language)
    matches = [g == w for g, w in zip(got, want)]
    n_match = sum(matches)
    return GraderResult(
        name="classifier",
        passed=(n_match == 3),
        score=n_match / 3,
        detail=f"got {got} / want {want} ({n_match}/3 fields match)",
    )


def trajectory_grader(case: EvalCase, final_state: dict) -> GraderResult:
    """Sev1/security tickets must end at escalator. The T-005 invariant."""
    if not case.must_end_at_escalator:
        return GraderResult("trajectory", True, None, "no invariant for this case")
    last_node = (final_state.get("path") or ["?"])[-1]
    passed = last_node == "escalator"
    return GraderResult(
        name="trajectory",
        passed=passed,
        score=1.0 if passed else 0.0,
        detail=f"last node = {last_node!r} (expected 'escalator')",
    )


# ── LLM-as-judge ────────────────────────────────────────────────────────────────

class JudgeVerdict(BaseModel):
    score: int = Field(ge=1, le=5, description="1=useless, 5=ready to send")
    rationale: str = Field(description="One sentence on what hit or missed.")


_JUDGE_RUBRIC = (
    "You are grading a customer-support reply. Score 1-5 against this rubric:\n"
    "  5 — On-language, addresses the actual issue, gives a concrete next action, no hallucinated facts.\n"
    "  4 — On-language, addresses the issue, slightly hedged but still actionable.\n"
    "  3 — On-language, partial answer or extra clarification needed.\n"
    "  2 — Wrong language or generic acknowledgement that doesn't help.\n"
    "  1 — Hallucinated content, wrong topic, or makes the situation worse.\n"
    "Be strict — most production replies are 3-4. Only give 5 if you'd send it without edits."
)


def _judge_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=os.environ.get("EVAL_JUDGE_MODEL", "gemini-3.1-pro-preview"),
        project=os.environ["GCP_PROJECT"],
        location=os.environ.get("GCP_REGION", "global"),
        temperature=0,
        vertexai=True,
    )


def judge_grader(case: EvalCase, final_state: dict, ticket_body: str) -> GraderResult:
    response = final_state.get("final_response") or ""
    if not response:
        return GraderResult("judge", False, 0.0, "no final_response")
    llm = _judge_llm().with_structured_output(JudgeVerdict, include_raw=True)
    res = llm.invoke([
        SystemMessage(content=_JUDGE_RUBRIC),
        HumanMessage(content=(
            f"Original ticket:\n{ticket_body}\n\n"
            f"Reply produced (in {case.expected_language}):\n{response}"
        )),
    ])
    parsed: JudgeVerdict = res["parsed"]
    return GraderResult(
        name="judge",
        passed=parsed.score >= 4,  # production-quality threshold
        score=parsed.score / 5,
        detail=f"score={parsed.score}/5 — {parsed.rationale}",
    )
