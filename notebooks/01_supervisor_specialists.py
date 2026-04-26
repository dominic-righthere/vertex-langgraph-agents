# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # 01 — Supervisor + specialists on Vertex AI Gemini
#
# Runs the LangGraph supervisor + classifier + responder + (conditional) escalator graph
# over 10 synthetic customer-support tickets. Shows per-ticket traces and a metrics rollup.
#
# Prereqs:
# - GCP project + Vertex AI API enabled
# - Service-account JSON key path in `GOOGLE_APPLICATION_CREDENTIALS`
# - `GCP_PROJECT` and `GCP_REGION` set in `.env`

# %%
import json
import os
from pathlib import Path
from statistics import mean

import pandas as pd
from dotenv import load_dotenv

from src.agents import build_graph

load_dotenv()

# %%
try:
    REPO_ROOT = Path(__file__).resolve().parents[1]
except NameError:  # __file__ undefined under Jupyter kernel
    REPO_ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists())
TICKETS_PATH = REPO_ROOT / "data" / "tickets.json"
tickets = json.loads(TICKETS_PATH.read_text())
print(f"Loaded {len(tickets)} tickets")

# %%
graph = build_graph(with_reflection=False)

# %% [markdown]
# ## Run the graph over each ticket

# %%
results: list[dict] = []

for t in tickets:
    state = {
        "ticket_id": t["id"],
        "subject": t["subject"],
        "body": t["body"],
        "customer_tier": t["customer_tier"],
        "path": [],
        "metrics": [],
    }
    try:
        final_state = graph.invoke(state)
    except Exception as e:
        print(f"❌ {t['id']}: {e}")
        continue

    results.append({
        "id": t["id"],
        "subject": t["subject"][:60],
        "language": final_state.get("language"),
        "category": final_state.get("category"),
        "priority": final_state.get("priority"),
        "resp_conf": final_state.get("responder_confidence"),
        "escalated": "escalator" in final_state.get("path", []),
        "path": " → ".join(final_state.get("path", [])),
        "final_response": (final_state.get("final_response") or "")[:200],
        "escalation_brief": (final_state.get("escalation_brief") or "")[:300],
        "metrics": final_state.get("metrics", []),
    })

print(f"Processed {len(results)} tickets")

# %% [markdown]
# ## Per-ticket trace

# %%
trace_df = pd.DataFrame([
    {k: r[k] for k in ["id", "language", "category", "priority", "resp_conf", "escalated", "path"]}
    for r in results
])
trace_df

# %% [markdown]
# ## Metrics rollup

# %%
def flat_metrics(rs):
    rows = []
    for r in rs:
        for m in r["metrics"]:
            rows.append({"ticket": r["id"], **m})
    return rows

metrics_df = pd.DataFrame(flat_metrics(results))
metrics_df.groupby("node").agg(
    n=("latency_ms", "count"),
    mean_latency_ms=("latency_ms", "mean"),
    mean_input_tokens=("input_tokens", "mean"),
    mean_output_tokens=("output_tokens", "mean"),
).round(1)

# %% [markdown]
# ## Per-ticket totals

# %%
per_ticket = metrics_df.groupby("ticket").agg(
    total_latency_ms=("latency_ms", "sum"),
    total_input_tokens=("input_tokens", "sum"),
    total_output_tokens=("output_tokens", "sum"),
).round(1)
per_ticket.insert(0, "summary", [r["subject"][:60] for r in results])
per_ticket

# %% [markdown]
# ## Spot-check: one JP ticket, full response

# %%
jp_sample = next((r for r in results if r["language"] == "ja"), None)
if jp_sample:
    print("---", jp_sample["id"], jp_sample["subject"])
    print("Category:", jp_sample["category"])
    print("Confidence:", jp_sample["resp_conf"])
    print("Final response:\n", jp_sample["final_response"])
    if jp_sample["escalated"]:
        print("Escalation brief:\n", jp_sample["escalation_brief"])


# %% [markdown]
# ## Observations (from the live run, gemini-3.1-flash-lite-preview / global)
#
# - **Escalation rate: 6/10.** T-001, T-002, T-003, T-005, T-006, T-007 all dropped below the
#   0.70 confidence threshold. T-005 (sev1 cross-tenant data leak) and T-003 (production 503s)
#   are *correct* escalations — a human triager would page someone for both. T-001 (login bug)
#   and T-007 (auth-error in JP docs) are borderline; a senior could resolve both with one
#   follow-up question. T-006 (feature request) is over-escalated — a templated "thanks, on the
#   roadmap" reply would be enough.
# - **JP routing is clean.** All three JP tickets (T-002, T-007, T-010) were detected as `ja`
#   and the responder replied in JP. Spot-check on T-002 confirms natural-sounding business JP
#   ("お問い合わせいただきありがとうございます…"). The escalation brief is correctly in EN per
#   the spec — different audience.
# - **Category accuracy: 10/10.** No miscategorizations. Edge cases handled well: T-009 (SAML
#   SSO group mapping) → `auth`, T-010 (asking for JP support) → `other`, T-002 (3x bill spike)
#   → `billing`. T-005 was correctly flagged `security` + `sev1`.
# - **Latency: avg 5.2s/ticket, escalated tickets ~6.5s, finalized tickets ~3.4s.** The
#   ~2× spread is the escalator node adding ~2.4s. Sub-5s only for the finalize path. For a
#   real "fast tier" SLO, escalation needs to be async (queue the brief, ack the customer).
# - **Tokens/cost: ~656 in / ~269 out per ticket, ~$0.0006/ticket** at gemini-3.1-flash-lite
#   posted pricing ($0.25/1M input, $1.50/1M output). 10-ticket run = sub-cent. A 100k/day
#   support team would cost ~$60/day at this model — well below the cost of one human FTE.
# - **Latency bottleneck: responder, not classifier or escalator.** All three nodes land
#   ~1.9–2.4s mean — Gemini's structured-output overhead is small. Responder is largest because
#   output tokens are largest (avg ~85). For lower latency, swap responder to `gemini-3-flash-preview`
#   (faster generation) while keeping classifier/escalator on Flash-Lite (cost-optimal).
