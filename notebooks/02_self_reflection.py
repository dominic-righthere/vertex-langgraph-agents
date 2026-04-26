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
# ## Observations (from the live run, gemini-3.1-flash-lite-preview / global)
#
# - **Outcome change: 6/10 tickets flipped escalate → finalize.** T-001, T-002, T-003, T-005,
#   T-006, T-007. All started at 0.40–0.60 confidence and were lifted to 0.95 by the reflection
#   node. The other four (T-004, T-008, T-009, T-010) were already above threshold — reflection
#   did nothing for them but cost an extra LLM call.
# - **Cost of reflection: +149 input tokens (+22%), −3 output tokens (~flat), +1.1s latency
#   (+21%), +$0.00003/ticket (+5%) on gemini-3.1-flash-lite pricing.** The token math is
#   asymmetric because reflection mostly *re-reads* the draft (input) rather than writing
#   significantly more.
# - **Qualitative: where reflection helped.** T-001 direct draft asked two clarifying questions
#   (error code? password manager?). Reflected version asks a single, sharper one (registered
#   email? clear cache?). Tighter, more actionable. Same pattern on T-006: direct hedged on a
#   feature request; reflected committed to a clear "no, but here's the alternative." Reflection
#   reads the room and trims hedging.
# - **Qualitative: where reflection hurt.** **T-005 is the failure case.** A sev1 cross-tenant
#   data leak — direct mode correctly held confidence at 0.60 and escalated. Reflection
#   talked itself into 0.95 and finalized with a generic "we are investigating" reply. *A
#   confident bad answer is worse than an honest "I don't know."* Production gate: skip
#   reflection when `priority == "sev1"` or `category == "security"`.
# - **Language effect: roughly equal.** Both JP (T-002, T-007) and EN (T-001, T-003, T-005,
#   T-006) tickets crossed the threshold post-reflection. JP reflection on T-007 produced
#   slightly more polite/structured JP than the direct draft — probably an artifact of the
#   model getting a second shot at register-matching.
# - **Break-even.** Reflection adds ~$0.00003/ticket and ~1.1s of latency to *eliminate* the
#   escalation queue. If a single human escalation costs more than ~$3 of analyst time
#   (basically all of them do), reflection pays for itself in the first 100k tickets — and that
#   ignores the customer-experience win of an instant reply. **But:** the T-005 failure case
#   means reflection can't be the default for everything. Right gate is `if priority not in
#   {"sev1"} and category not in {"security"}: enable reflection`. Customer tier doesn't move
#   the needle in this dataset — both `enterprise` and `standard` tickets benefit equally.
