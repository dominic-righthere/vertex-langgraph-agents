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
# ## Observations to fill in
#
# After running:
#
# - Which tickets triggered escalation? Does that match what a human triager would do?
# - Did Japanese tickets route cleanly through the JA path of the responder?
# - Category distribution — any miscategorizations? Which tickets are genuinely ambiguous?
# - Average latency per ticket (sum across nodes) — is it sub-5s for the fast tier?
# - Total tokens per ticket — what's the rough per-ticket cost at posted Gemini Flash pricing?
# - Which agent is the latency bottleneck? (Classifier structured output vs Responder generation vs Escalator)
#
# Use these observations to fill the README findings table.
