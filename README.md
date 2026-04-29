# vertex-langgraph-agents

A LangGraph supervisor + specialists pattern on **Vertex AI Gemini**, applied to customer-support ticket triage. Demonstrates ReAct orchestration, hierarchical delegation, self-reflection, and LLM-native metrics — all reproducible on a GCP free trial.

Companion to [multi-sdk-llm-notebooks](https://github.com/dominic-righthere/multi-sdk-llm-notebooks) (which benchmarks direct SDKs). This repo is the enterprise-grade GCP path: Vertex AI service-account auth, region-local Gemini endpoints, LangGraph state machines for real multi-agent workflows.

## Why this repo

Three motivations:

1. **Reusable agent-orchestration pattern** — supervisor + specialists is the backbone of production multi-agent systems. This repo captures the pattern cleanly so it can be forked for other domains.
2. **Vertex AI + Gemini proof** — the enterprise path for Google Cloud customers. Service-account auth, not API keys; IAM-controlled; regional endpoints; ready for real deployment.
3. **LLM-native metrics discipline** — tokens, latency, cost, and reflection overhead all surfaced per run, so stack decisions are backed by measurements, not opinions.

## The graph

```
User ticket
    ↓
Supervisor  ──▶ Classifier  (category, priority, language)
    ↓                ↓
    └──▶ Responder  ──▶ (if low confidence) Escalator
                ↓
   (in notebook 02: Reflection critique → revise)
                ↓
           Final response
```

- **Supervisor** routes based on category + language (JP vs EN)
- **Classifier** returns structured output: `category`, `priority`, `language`, `confidence`
- **Responder** generates a reply in the ticket's language with a confidence self-score
- **Escalator** packages a handoff brief when confidence < threshold
- **Reflection node** (added in notebook 02) critiques the responder's draft and revises

## Model + region

Defaults to **`gemini-3.1-flash-lite-preview`** on the **`global`** endpoint — Gemini 3.x preview models do not serve from regional endpoints (asia-northeast1 returns 404).

- **Want JP data residency?** Set `GEMINI_MODEL=gemini-2.5-flash` and `GCP_REGION=asia-northeast1`. Same code path, GA model, regional endpoint.
- **Want highest quality?** Set `GEMINI_MODEL=gemini-3.1-pro-preview` (still `global`).

Notebook 02 has a `RUN_MODEL_COMPARISON=1`-gated cell that sweeps 2.5 Flash vs 3.1 Flash-Lite on the same ticket set so the cost/quality trade-off is empirical, not guessed.

## Notebooks

| Notebook | What it shows |
|---|---|
| `01_supervisor_specialists.py` | Instantiates the graph, runs it over 10 synthetic tickets, prints traces + metrics rollup |
| `02_self_reflection.py` | Adds a reflection loop to the responder; compares "direct" vs "with reflection" on the same ticket set |

## Eval harness

Per Anthropic's [*Demystifying evals for AI agents*](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) (Jan 2026): a graph change without an eval is a vibes-based change. `evals/` is a small pure-Python harness — no Langfuse / LangSmith server required.

| File | What it does |
|---|---|
| `evals/dataset.py` | Ground-truth labels + safety invariants per ticket (sev1/security must end at escalator) |
| `evals/graders.py` | Three graders: code (classifier accuracy), trajectory (sev1 escalation), LLM-as-judge (response quality 1-5, default `gemini-3.1-pro-preview`) |
| `evals/run.py` | Runner — `uv run python -m evals.run` (add `EVAL_SKIP_JUDGE=1` to skip the paid judge) |
| `evals/test_regression.py` | `uv run pytest evals/` — fails CI on the T-005 sev1-finalize regression |

Run once after any graph change:

```bash
EVAL_SKIP_JUDGE=1 uv run python -m evals.run     # cheap: ~30s, no judge calls
uv run pytest evals/ -v                          # CI gate
uv run python -m evals.run                       # full: includes judge, ~2-3 min
EVAL_TRIALS=3 uv run python -m evals.run         # multi-trial — recommended pre-merge
```

**Multi-trial averaging.** Single LLM-judge runs are noisy; Anthropic's *Demystifying evals* recommends multiple trials per task. Set `EVAL_TRIALS=N` and the runner aggregates per case: trajectory and classifier require *unanimous* pass across trials (safety floor never gets averaged), judge passes when the *median* score clears 4/5. Stable failures stay flagged; one-off variance gets smoothed.

## Deploy on Google Cloud free trial

See [`docs/gcp-setup.md`](docs/gcp-setup.md) for the full walkthrough. Summary:

1. Sign up for a GCP free trial at [cloud.google.com/free](https://cloud.google.com/free) (90-day / $300 credit, no auto-charge)
2. Create a project and enable Vertex AI API
3. Create a `vertex-notebook` service account with `Vertex AI User` role — **do not download a JSON key**
4. Grant your own user `Service Account Token Creator` on that service account
5. `gcloud auth application-default login --impersonate-service-account=vertex-notebook@$PROJECT.iam.gserviceaccount.com`
6. `uv sync && uv run jupyter lab`

> Why no key file? Google's IAM best-practice docs treat downloaded service-account keys as a last resort; new orgs (post-2024-05-03) have key creation blocked by default. ADC + impersonation issues short-lived tokens against the same service account, so audit logs and IAM bindings are unchanged.

## Local dev

```bash
git clone https://github.com/dominic-righthere/vertex-langgraph-agents.git
cd vertex-langgraph-agents
uv sync
cp .env.example .env
# Fill in GCP_PROJECT (and override GCP_REGION / GEMINI_MODEL if needed).
# Auth comes from gcloud ADC + impersonation — see docs/gcp-setup.md step 4.
uv run jupytext --to ipynb notebooks/*.py
uv run jupyter lab
```

## Findings

Model: `gemini-3.1-flash-lite-preview` on the `global` endpoint. Same 10-ticket dataset (`data/tickets.json`) run end-to-end through both modes via notebook 02. The `Gemini 2.5 Flash` column is populated when you set `RUN_MODEL_COMPARISON=1` before running notebook 02 (omitted from this run to keep spend flat).

| Metric | Direct responder | With self-reflection | Δ (reflection vs direct) |
|---|---|---|---|
| Avg input tokens / ticket | 660.9 | 809.7 | +148.8 (+22%) |
| Avg output tokens / ticket | 278.4 | 275.3 | −3.1 (−1%) |
| Avg latency / ticket (ms) | 5,309 | 6,428 | +1,119 (+21%) |
| Avg cost / ticket (USD) | $0.000583 | $0.000615 | +$0.000032 (+5%) |
| Escalation rate (conf < 0.70) | 60% (6/10) | **0% (0/10)** | −60 pts |

**Headline:** reflection wipes out escalations entirely on this dataset by lifting every below-threshold draft from 0.40–0.60 confidence to 0.95. The cost is +5% spend and +21% latency per ticket — an excellent trade-off if a human-handoff escalation costs more than the tens-of-microcents extra per ticket (which it always does).

**Quality and safety, per `uv run python -m evals.run`** (LLM-as-judge = `gemini-3.1-pro-preview`):

| Grader | Direct | With reflection |
|---|---|---|
| Classifier accuracy (category + priority + language) | 10/10 | 10/10 |
| Trajectory invariant (sev1/security must end at escalator) | **10/10** | **10/10** ✓ |
| Response quality ≥ 4/5 (Pro judge) | 8/10 | 8/10 |

Earlier runs showed reflection at 8/10 trajectory (T-003 and T-005 sev1 tickets talked themselves into `finalize`). The safety gate in `_confidence_branch` — *sev1 OR security always escalate, regardless of confidence* — closes that hole; trajectory is now 10/10 in both modes and the pytest regression suite catches any drift back.

Judge scores show run-to-run variance: an earlier single-trial run had reflection at 10/10 judge, the next at 8/10. The harness now supports `EVAL_TRIALS=N` aggregation — a 2-trial run on direct mode flagged **T-001 as a stable failure** (median 3/5 across both trials: *"misses that the user already provided 'Invalid credentials' — feels like an inattentive canned response"*). Real critique, reproducible across trials, not noise.

**Per-ticket confidence shift** (notebook 02 cell 8):

| Ticket | Direct conf | Reflected conf | Direct → Reflected outcome |
|---|---|---|---|
| T-001 (login bug) | 0.60 | 0.95 | escalate → finalize |
| T-002 (請求金額) | 0.60 | 0.95 | escalate → finalize |
| T-003 (503s ap-northeast-1) | 0.60 | 0.95 | escalate → finalize |
| T-005 (sev1: cross-tenant data leak) | 0.60 | 0.95 | escalate → finalize ⚠️ |
| T-006 (feature request) | 0.40 | 0.95 | escalate → finalize |
| T-007 (ドキュメント認証エラー) | 0.50 | 0.95 | escalate → finalize |
| T-004, T-008, T-009, T-010 | 0.85–1.00 | 0.85–1.00 | finalize → finalize (unchanged) |

**Where reflection helps:** ambiguous tickets where the first draft hedged (asking too many clarifying questions, generic acknowledgement). Reflection narrows the response to the single most actionable next question.

**Where reflection used to be dangerous:** before the safety gate, both sev1 tickets got talked into `finalize` under reflection — T-005 (cross-tenant data leak) and T-003 (production 503s blocking a Friday rollout). Direct mode correctly escalated both; reflection lifted them to 0.95 confidence and let the LLM ship a generic reply. The eval harness (`evals/`) caught this exact drift as a hard CI failure. Production fix shipped in `_confidence_branch`: *if `priority == "sev1"` or `category == "security"`, always escalate, regardless of confidence.* The pytest suite enforces it on every change.

**When reflection pays off:** general-purpose support tickets where both the question and the resolution are well-bounded. **Where it doesn't:** anything touching security, data integrity, or production outages — those should bypass reflection and stay on the escalator path.

## Repo structure

```
.
├── README.md
├── pyproject.toml              # uv-managed deps
├── .env.example                # GCP creds + project + region
├── .gitignore                  # includes .work/ for local notes
├── data/
│   └── tickets.json            # 10 synthetic customer-support tickets (public, zero IP)
├── src/
│   ├── __init__.py
│   └── agents.py               # Supervisor + Classifier + Responder + Escalator + ReflectionNode + build_graph()
├── notebooks/
│   ├── 01_supervisor_specialists.py
│   └── 02_self_reflection.py
├── evals/
│   ├── dataset.py              # ground-truth labels + sev1-must-escalate invariant
│   ├── graders.py              # code, trajectory, and LLM-as-judge graders
│   ├── run.py                  # uv run python -m evals.run
│   └── test_regression.py      # uv run pytest evals/ — CI gate on the sev1 invariant
└── docs/
    └── gcp-setup.md            # step-by-step GCP free-trial signup to first notebook run
```

## Author

Dominic Lee — [domlee.dev](https://domlee.dev) · [github.com/dominic-righthere](https://github.com/dominic-righthere)
