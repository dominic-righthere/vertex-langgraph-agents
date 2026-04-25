# GCP free trial + Vertex AI — step-by-step setup

~30 minutes end-to-end. Needs a credit card for identity verification (no auto-charges during the $300 / 90-day free trial).

## 1. Sign up for the free trial

1. Go to **[cloud.google.com/free](https://cloud.google.com/free)**
2. Click **Get started for free** → follow the signup flow
3. Identity verification requires a credit card but Google does not auto-charge after the trial ends; the account reverts to free-tier quotas

## 2. Create a project

1. Console: **[console.cloud.google.com](https://console.cloud.google.com/)**
2. Top navigation → project selector → **NEW PROJECT**
3. Name it something obvious (e.g. `vertex-langgraph-lab`) and note the generated project ID (e.g. `vertex-langgraph-lab-123456`). Save it — you'll need it for `.env`.

## 3. Enable the Vertex AI API

1. Left nav → **APIs & Services** → **Library**
2. Search *"Vertex AI API"* → click it → **Enable**
3. Wait ~30 seconds for activation

## 4. Create a service account + download key

1. Left nav → **IAM & Admin** → **Service Accounts**
2. Click **Create service account**
3. Name: `vertex-notebook` — click **Create and continue**
4. Role: search and add **Vertex AI User** — click **Continue** → **Done**
5. Find the new service account in the list → click the actions menu (⋮) → **Manage keys**
6. **Add key** → **Create new key** → **JSON** → **Create**. A JSON file downloads to your machine; save it somewhere stable (e.g. `~/.config/gcp/vertex-notebook.json`) and **never commit it to git**.

## 5. Configure the repo

```bash
cd /path/to/vertex-langgraph-agents
cp .env.example .env
```

Edit `.env`:

```
GOOGLE_APPLICATION_CREDENTIALS=/Users/dom/.config/gcp/vertex-notebook.json
GCP_PROJECT=vertex-langgraph-lab-123456
GCP_REGION=asia-northeast1
GEMINI_MODEL=gemini-2.5-flash
```

> **Region note:** `asia-northeast1` = Tokyo. Keeps inference latency low and data-residency Japan-local — the pattern JP enterprise customers care about. For non-JP workloads, `us-central1` is a safe default.

## 6. Install deps + convert notebooks

```bash
uv sync
uv run jupytext --to ipynb notebooks/*.py
uv run jupyter lab
```

Open `notebooks/01_supervisor_specialists.ipynb` in the browser → Run All.

## 7. Verify and iterate

Expected output of notebook 01:

- A trace table showing each ticket's routing path (supervisor → classifier → responder → finalize|escalator)
- A metrics rollup with per-node latency and token counts
- A per-ticket totals table
- A spot-check showing one Japanese ticket's full response

If the first cells fail:

| Error | Fix |
|---|---|
| `DefaultCredentialsError` | `GOOGLE_APPLICATION_CREDENTIALS` path is wrong or the JSON file is missing |
| `PermissionDenied: vertexai.models.get` | Service account is missing the Vertex AI User role |
| `API has not been used in project X before or it is disabled` | Vertex AI API not enabled — go back to step 3 |
| `NotFound: Publisher Model` | `GEMINI_MODEL` name doesn't match what's available in `GCP_REGION` — try `gemini-2.5-flash` in `us-central1` or `asia-northeast1` |

## 8. Then notebook 02

Once 01 is green, open `notebooks/02_self_reflection.ipynb`. Same flow. Produces a direct-vs-with-reflection comparison and a qualitative diff on one ticket where the outcome changed.

## 9. Fill the findings table in README

After both notebooks run cleanly, capture:

- Average tokens per ticket for each mode
- Average latency per ticket
- Average cost per ticket at posted Gemini Flash pricing
- Escalation rate (% of tickets that ended at the escalator node)
- Qualitative response quality — two sentences on when reflection helped vs when it was overkill

Those go in the **Findings** section of `README.md` and become the interview talking points.

## 10. Push to GitHub

```bash
gh repo create vertex-langgraph-agents --public --source=. --push
# or:
git remote add origin https://github.com/dominic-righthere/vertex-langgraph-agents.git
git push -u origin main
```

**Manually pin the repo** at [github.com/dominic-righthere](https://github.com/dominic-righthere) (Customize your pins). The CLI does not support pinning.

## Watchouts

- **Do not commit the service-account JSON.** The `.gitignore` in the repo excludes `*.json` at root and explicitly allows `data/*.json` only. Keep your key file outside the repo.
- **Free-trial credits expire after 90 days.** The notebooks cost roughly $0.10–0.50 per full run at Gemini Flash rates — well within free-tier headroom.
- **Rate limits.** First few invocations may rate-limit on a brand-new project. If you hit it, wait 60 seconds and rerun — Google raises quotas for verified accounts within minutes.
- **Regional model availability.** Not every Gemini model is live in every region. If `asia-northeast1` doesn't have your target model, switch `GCP_REGION` to `us-central1` for the experiment.

## Watchouts for interviews

- **"Why service account, not API key?"** — Enterprise-grade. IAM-controlled, rotatable, revokable, auditable. API keys leak in logs and repos. Service accounts match how GCP customers actually deploy.
- **"Why `asia-northeast1`?"** — Data residency for Japan customers. Latency local to the Tokyo region. Matches the procurement posture of JP enterprises.
- **"How would you scale this to a real customer?"** — Replace the in-memory state with Firestore; replace synchronous `graph.invoke()` with LangGraph's streaming; add guardrails around the Escalator handoff (e.g. Cloud Tasks with a human reviewer). Happy to whiteboard the production architecture on request.
