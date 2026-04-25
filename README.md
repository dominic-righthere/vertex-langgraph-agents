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

## Notebooks

| Notebook | What it shows |
|---|---|
| `01_supervisor_specialists.py` | Instantiates the graph, runs it over 10 synthetic tickets, prints traces + metrics rollup |
| `02_self_reflection.py` | Adds a reflection loop to the responder; compares "direct" vs "with reflection" on the same ticket set |

## Deploy on Google Cloud free trial

See [`docs/gcp-setup.md`](docs/gcp-setup.md) for the full walkthrough. Summary:

1. Sign up for a GCP free trial at [cloud.google.com/free](https://cloud.google.com/free) (90-day / $300 credit, no auto-charge)
2. Create a project and enable Vertex AI API
3. Create a service account with `Vertex AI User` role; download the JSON key
4. Point `GOOGLE_APPLICATION_CREDENTIALS` at the key file
5. `uv sync && uv run jupyter lab`

## Local dev

```bash
git clone https://github.com/dominic-righthere/vertex-langgraph-agents.git
cd vertex-langgraph-agents
uv sync
cp .env.example .env
# Fill in GOOGLE_APPLICATION_CREDENTIALS path + project + region
uv run jupytext --to ipynb notebooks/*.py
uv run jupyter lab
```

## Findings

*(Fill after running both notebooks.)*

| Metric | Direct responder (`01`) | With self-reflection (`02`) |
|---|---|---|
| Avg tokens per ticket | ___ | ___ |
| Avg latency per ticket (ms) | ___ | ___ |
| Avg cost per ticket (USD) | ___ | ___ |
| Escalation rate (% below-threshold) | ___ | ___ |
| Qualitative response quality | ___ | ___ |
| When reflection pays off | ___ | ___ |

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
└── docs/
    └── gcp-setup.md            # step-by-step GCP free-trial signup to first notebook run
```

## Author

Dominic Lee — [domlee.dev](https://domlee.dev) · [github.com/dominic-righthere](https://github.com/dominic-righthere)
