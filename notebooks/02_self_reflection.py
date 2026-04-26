# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
# ---

# %% [markdown]
# # 02 — Self-reflection loop, comparing with vs without
#
# Same graph as notebook 01, but `build_graph(with_reflection=True)` inserts a reflection
# node between the responder and the confidence-gated branch. The reflection node
# critiques the draft response and returns a revised version with an updated
# confidence score.
#
# Compares:
# - Direct responder (notebook 01 path)
# - Responder → Reflection (this notebook)
#
# Does self-reflection actually help? Measure: response quality (subjective rollup),
# tokens spent (objective), latency added, escalation-rate change.

# %%
import json
from pathlib import Path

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


# %% [markdown]
# ## Run BOTH graphs on the same ticket set

# %%
def run(graph, tickets) -> list[dict]:
    rows = []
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
            final = graph.invoke(state)
        except Exception as e:
            print(f"❌ {t['id']}: {e}")
            continue
        rows.append({
            "id": t["id"],
            "resp_conf": final.get("responder_confidence"),
            "escalated": "escalator" in final.get("path", []),
            "draft": final.get("draft_response"),
            "revised": final.get("revised_response"),
            "final_response": (final.get("final_response") or "")[:250],
            "metrics": final.get("metrics", []),
        })
    return rows

direct = run(build_graph(with_reflection=False), tickets)
reflected = run(build_graph(with_reflection=True), tickets)

# %% [markdown]
# ## Rollup: tokens, latency, escalation rate

# %%
def totals(rows: list[dict]) -> dict:
    def flat():
        for r in rows:
            for m in r["metrics"]:
                yield m
    lat = [m["latency_ms"] for m in flat()]
    ins = [m["input_tokens"] for m in flat()]
    outs = [m["output_tokens"] for m in flat()]
    return {
        "n_tickets": len(rows),
        "total_latency_ms": round(sum(lat), 1),
        "avg_latency_ms_per_ticket": round(sum(lat) / len(rows), 1) if rows else 0,
        "avg_input_tokens_per_ticket": round(sum(ins) / len(rows), 1) if rows else 0,
        "avg_output_tokens_per_ticket": round(sum(outs) / len(rows), 1) if rows else 0,
        "escalation_rate": round(sum(1 for r in rows if r["escalated"]) / len(rows), 3) if rows else 0,
    }

comparison = pd.DataFrame([
    {"mode": "direct", **totals(direct)},
    {"mode": "with_reflection", **totals(reflected)},
])
comparison

# %% [markdown]
# ## Per-ticket confidence shift
#
# Did reflection move any tickets across the confidence threshold? Those are the
# tickets where reflection actually changed the outcome (escalate vs finalize).

# %%
direct_map = {r["id"]: r for r in direct}
reflected_map = {r["id"]: r for r in reflected}

deltas = []
for tid, d in direct_map.items():
    r = reflected_map.get(tid)
    if not r:
        continue
    deltas.append({
        "id": tid,
        "direct_conf": round(d["resp_conf"], 3) if d["resp_conf"] is not None else None,
        "reflected_conf": round(r["resp_conf"], 3) if r["resp_conf"] is not None else None,
        "direct_escalated": d["escalated"],
        "reflected_escalated": r["escalated"],
        "outcome_changed": d["escalated"] != r["escalated"],
    })

pd.DataFrame(deltas).sort_values("direct_conf")

# %% [markdown]
# ## Model comparison: 2.5 Flash (regional) vs 3.1 Flash-Lite (global)
#
# Re-runs the with-reflection graph under each model. The 2.5 run uses
# asia-northeast1 (JP residency); the 3.1 run uses the global endpoint
# (Gemini 3.x preview models do not serve from regional endpoints).
# Compares total tokens, latency, escalation rate.
#
# Doubles graph runs and per-ticket spend, so this is opt-in:
# set `RUN_MODEL_COMPARISON=1` in the environment before running this cell.

# %%
import os

if os.environ.get("RUN_MODEL_COMPARISON") == "1":
    rows = []
    for model, region in [
        ("gemini-2.5-flash", "asia-northeast1"),
        ("gemini-3.1-flash-lite-preview", "global"),
    ]:
        os.environ["GEMINI_MODEL"] = model
        os.environ["GCP_REGION"] = region
        rs = run(build_graph(with_reflection=True), tickets)
        rows.append({"model": model, "region": region, **totals(rs)})
    model_comparison = pd.DataFrame(rows)
else:
    model_comparison = None
    print("Set RUN_MODEL_COMPARISON=1 to run the 2.5-vs-3.1 sweep.")

model_comparison

# %% [markdown]
# ## Qualitative diff on one ticket
#
# Pick a ticket where reflection fired and print both versions side by side.

# %%
for tid, d in direct_map.items():
    r = reflected_map.get(tid)
    if not r or not r.get("draft") or not r.get("revised"):
        continue
    if d["final_response"] != r["final_response"]:
        print("=== Ticket", tid, "===")
        print("--- direct ---")
        print((d["final_response"] or "")[:400])
        print("\n--- with reflection (revised) ---")
        print((r["final_response"] or "")[:400])
        break


# %% [markdown]
# ## Observations to fill in
#
# - How many tickets did reflection change the outcome for (escalate ⇄ finalize)?
# - Token/latency cost of reflection (the second row vs the first in the comparison table)
# - Qualitative: where did reflection actually improve response quality, and where was it overkill?
# - Does reflection disproportionately help Japanese responses, English responses, or neither?
# - What's the break-even: for which customer tier or priority is reflection worth the added cost?
#
# Use these to fill the findings table in README.md.
