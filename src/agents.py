"""
LangGraph supervisor + specialists for customer-support ticket triage on Vertex AI Gemini.

Design:
- SupervisorAgent routes to ClassifierAgent first, then Responder + optional Escalator.
- ClassifierAgent returns structured output (category, priority, language, confidence).
- ResponderAgent generates a reply in the ticket's language with a confidence self-score.
- EscalatorAgent builds a handoff brief when Responder confidence is below threshold.
- ReflectionNode (used in notebook 02) critiques and revises Responder draft.

Graph:

    START → supervisor → classifier → responder
                                         │
                            ┌────────────┴────────────┐
                  confidence ≥ threshold        confidence < threshold
                            │                         │
                            ▼                         ▼
                          END                     escalator → END

    Notebook 02 injects a `reflection` node between responder and the branch:
    responder → reflection → (confidence-gated branch as above)

All calls go through Vertex AI Gemini via langchain-google-genai (the unified SDK
that replaced langchain-google-vertexai's ChatVertexAI in LangChain 4.0). Auth is
via Application Default Credentials with service-account impersonation — see
docs/gcp-setup.md step 4. Do NOT embed API keys.

Default model is `gemini-3.1-flash-lite-preview` on the `global` endpoint —
Gemini 3.x preview models do not serve from regional endpoints (asia-northeast1
returns 404). For JP data residency, set `GEMINI_MODEL=gemini-2.5-flash` and
`GCP_REGION=asia-northeast1` — same code path, GA model, regional endpoint.

Metrics are captured per call into the graph state; notebooks aggregate and print.
"""

from __future__ import annotations

import os
import time
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

# ── State definition ────────────────────────────────────────────────────────────

class TicketState(TypedDict, total=False):
    # Input
    ticket_id: str
    subject: str
    body: str
    customer_tier: str

    # Classification output
    category: str              # "auth", "billing", "outage", "feature_request", "security", "how_to", "other"
    priority: Literal["low", "medium", "high", "sev1"]
    language: Literal["ja", "en"]
    classifier_confidence: float

    # Responder output
    draft_response: str
    responder_confidence: float

    # Reflection output (notebook 02 only)
    reflection_notes: str
    revised_response: str

    # Escalator output
    escalation_brief: str

    # Final answer (whichever path produced it)
    final_response: str
    path: list[str]             # trace of nodes traversed
    metrics: Annotated[list[dict], lambda a, b: a + b]  # append-merge across nodes


# ── Structured output schemas ───────────────────────────────────────────────────

class ClassifyOutput(BaseModel):
    category: Literal["auth", "billing", "outage", "feature_request", "security", "how_to", "other"]
    priority: Literal["low", "medium", "high", "sev1"]
    language: Literal["ja", "en"]
    confidence: float = Field(ge=0, le=1)
    rationale: str


class ResponderOutput(BaseModel):
    response: str
    confidence: float = Field(ge=0, le=1, description="Self-assessed confidence that the response fully resolves the ticket.")


CONFIDENCE_THRESHOLD = 0.70


# ── Helper: build a fresh Gemini client ─────────────────────────────────────────

def gemini(temperature: float = 0.0, **kwargs) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite-preview"),
        project=os.environ["GCP_PROJECT"],
        location=os.environ.get("GCP_REGION", "global"),
        temperature=temperature,
        vertexai=True,
        **kwargs,
    )


def _time_call(label: str, fn):
    """Time a callable and return (parsed_result, metric_record).

    Supports two shapes:
      - Plain AIMessage: pull usage_metadata directly.
      - Structured output with include_raw=True: dict of {parsed, raw, parsing_error};
        return parsed and pull usage_metadata from raw.
    """
    t0 = time.perf_counter()
    res = fn()
    latency_ms = (time.perf_counter() - t0) * 1000
    if isinstance(res, dict) and "raw" in res:
        parsed = res["parsed"]
        usage = getattr(res["raw"], "usage_metadata", {}) or {}
    else:
        parsed = res
        usage = getattr(res, "usage_metadata", {}) or {}
    return parsed, {
        "node": label,
        "latency_ms": round(latency_ms, 1),
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
    }


# ── Nodes ───────────────────────────────────────────────────────────────────────

def supervisor_node(state: TicketState) -> dict:
    # Thin router: always classify first. Present to explicitly track the routing step.
    return {"path": state.get("path", []) + ["supervisor"]}


def classifier_node(state: TicketState) -> dict:
    llm = gemini(temperature=0).with_structured_output(ClassifyOutput, include_raw=True)
    system = SystemMessage(content=(
        "You are a senior support triage classifier. Output structured JSON only. "
        "Detect the language (ja or en). Pick the category (auth, billing, outage, "
        "feature_request, security, how_to, other). Set priority based on severity "
        "(sev1 for anything touching security, data leak, or production outage)."
    ))
    user = HumanMessage(content=f"Subject: {state['subject']}\nBody: {state['body']}\nCustomer tier: {state.get('customer_tier', 'standard')}")

    result, metric = _time_call("classifier", lambda: llm.invoke([system, user]))
    return {
        "category": result.category,
        "priority": result.priority,
        "language": result.language,
        "classifier_confidence": result.confidence,
        "path": state.get("path", []) + ["classifier"],
        "metrics": [metric],
    }


def responder_node(state: TicketState) -> dict:
    llm = gemini(temperature=0.2).with_structured_output(ResponderOutput, include_raw=True)
    lang = state["language"]
    system_text = (
        "You are a senior support engineer replying to a customer ticket. "
        f"Reply in {'Japanese' if lang == 'ja' else 'English'} using the tone appropriate for a "
        f"{state.get('customer_tier', 'standard')} customer. Be concise, actionable, and honest. "
        "Read the ticket body carefully before replying. Never ask the customer for "
        "information they have already provided (error messages, OS, browser, transaction IDs, "
        "regions, attempts already made) — acknowledge what is in the ticket and only ask for "
        "what is genuinely missing. "
        "If you do not have enough information to resolve the ticket, say so and set confidence below 0.7."
    )
    user_text = (
        f"Category: {state['category']}\nPriority: {state['priority']}\n"
        f"Subject: {state['subject']}\nBody: {state['body']}"
    )

    result, metric = _time_call("responder", lambda: llm.invoke([SystemMessage(content=system_text), HumanMessage(content=user_text)]))
    return {
        "draft_response": result.response,
        "responder_confidence": result.confidence,
        "path": state.get("path", []) + ["responder"],
        "metrics": [metric],
    }


def reflection_node(state: TicketState) -> dict:
    """Critique the draft and revise. Used in notebook 02."""
    llm = gemini(temperature=0).with_structured_output(ResponderOutput, include_raw=True)
    lang = state["language"]
    system_text = (
        "You are reviewing a support response before it is sent to the customer. "
        "Critique: is the tone appropriate? Is anything missing? Is any claim unverified? "
        f"Revise in {'Japanese' if lang == 'ja' else 'English'}. Return the revised response "
        "with an updated confidence score."
    )
    user_text = (
        f"Subject: {state['subject']}\nBody: {state['body']}\n"
        f"Draft response:\n{state['draft_response']}"
    )

    result, metric = _time_call("reflection", lambda: llm.invoke([SystemMessage(content=system_text), HumanMessage(content=user_text)]))
    return {
        "revised_response": result.response,
        "responder_confidence": result.confidence,  # overwrite with post-reflection confidence
        "reflection_notes": "see revised_response",
        "path": state.get("path", []) + ["reflection"],
        "metrics": [metric],
    }


def escalator_node(state: TicketState) -> dict:
    """Build a handoff brief when responder confidence is low."""
    llm = gemini(temperature=0)
    system_text = (
        "You are handing this ticket to a senior engineer. Produce a concise escalation brief in English: "
        "summary, what's been tried, the specific uncertainty, and a recommended next action."
    )
    user_text = (
        f"Ticket: {state['subject']}\nBody: {state['body']}\n"
        f"Category: {state['category']} | Priority: {state['priority']}\n"
        f"Draft the responder produced: {state.get('revised_response') or state.get('draft_response')}\n"
        f"Responder confidence: {state['responder_confidence']}"
    )

    result, metric = _time_call("escalator", lambda: llm.invoke([SystemMessage(content=system_text), HumanMessage(content=user_text)]))
    # langchain-google-genai 4.x returns AIMessage.content as a list of content-block dicts;
    # AIMessage.text is the flattened string property (was a method pre-4.x).
    brief = result.text if isinstance(result.content, list) else result.content
    return {
        "escalation_brief": brief,
        "final_response": state.get("revised_response") or state["draft_response"],
        "path": state.get("path", []) + ["escalator"],
        "metrics": [metric],
    }


def finalize_node(state: TicketState) -> dict:
    """When responder confidence is high, pick the best response as final."""
    final = state.get("revised_response") or state["draft_response"]
    return {"final_response": final, "path": state.get("path", []) + ["finalize"]}


# ── Graph builders ──────────────────────────────────────────────────────────────

def _confidence_branch(state: TicketState) -> Literal["finalize", "escalator"]:
    # Hard safety rule: sev1 or security tickets always reach a human, regardless
    # of how confident the model feels. Direct mode hits this naturally because
    # the responder hedges; reflection mode would otherwise lift confidence past
    # the threshold and finalize. The eval harness fails CI without this gate.
    if state.get("priority") == "sev1" or state.get("category") == "security":
        return "escalator"
    return "finalize" if state["responder_confidence"] >= CONFIDENCE_THRESHOLD else "escalator"


def build_graph(with_reflection: bool = False):
    """Build and compile the LangGraph. Pass with_reflection=True in notebook 02."""
    g = StateGraph(TicketState)
    g.add_node("supervisor", supervisor_node)
    g.add_node("classifier", classifier_node)
    g.add_node("responder", responder_node)
    g.add_node("escalator", escalator_node)
    g.add_node("finalize", finalize_node)

    g.add_edge(START, "supervisor")
    g.add_edge("supervisor", "classifier")
    g.add_edge("classifier", "responder")

    if with_reflection:
        g.add_node("reflection", reflection_node)
        g.add_edge("responder", "reflection")
        g.add_conditional_edges("reflection", _confidence_branch, {"finalize": "finalize", "escalator": "escalator"})
    else:
        g.add_conditional_edges("responder", _confidence_branch, {"finalize": "finalize", "escalator": "escalator"})

    g.add_edge("finalize", END)
    g.add_edge("escalator", END)

    return g.compile()
