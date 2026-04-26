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

## 4. Create a service account + grant impersonation (no key download)

> Google's current guidance (IAM best-practices doc) is to **avoid creating downloaded service-account keys**. Orgs created on or after 2024-05-03 have key creation blocked by default. The flow below uses **Application Default Credentials with impersonation** — short-lived tokens, no static key file on disk, audit logs still attribute calls to the `vertex-notebook` service account.

You will need the [`gcloud` CLI](https://cloud.google.com/sdk/docs/install) installed locally.

1. Left nav → **IAM & Admin** → **Service Accounts** → **Create service account**
2. Name: `vertex-notebook` — click **Create and continue**
3. Role: search and add **Vertex AI User** — click **Continue**
4. **Grant users access to this service account** (still in the create-SA wizard) → under **Service account users role**, add **your own** Google account email and pick **Service Account Token Creator** (`roles/iam.serviceAccountTokenCreator`) — click **Done**
5. From your terminal, grab project ID and authenticate via impersonation:

   ```bash
   export PROJECT_ID=vertex-langgraph-lab-123456     # your project ID
   gcloud config set project "$PROJECT_ID"
   gcloud auth application-default login \
     --impersonate-service-account="vertex-notebook@${PROJECT_ID}.iam.gserviceaccount.com"
   ```

   This stores short-lived ADC at `~/.config/gcloud/application_default_credentials.json`. The SDK refreshes it automatically — you do not need to set `GOOGLE_APPLICATION_CREDENTIALS`. There is no long-lived key on disk.

If your org already has the `iam.disableServiceAccountKeyCreation` policy enforced, this is the only path that works. Even if it is not enforced, prefer it over downloading a JSON key.

## 5. Configure the repo

```bash
cd /path/to/vertex-langgraph-agents
cp .env.example .env
```

Edit `.env`:

```
GCP_PROJECT=vertex-langgraph-lab-123456
GCP_REGION=global
GEMINI_MODEL=gemini-3.1-flash-lite-preview
```

> No `GOOGLE_APPLICATION_CREDENTIALS` line — auth comes from the ADC + impersonation login in step 4. If you are working in a constrained environment that *requires* a key file, set `GOOGLE_APPLICATION_CREDENTIALS=/abs/path/to/key.json` and skip the impersonation login; everything else still works.

> **Region note:** `global` is required for Gemini 3.x preview models — they do not serve from regional endpoints. For JP data residency, switch `GEMINI_MODEL=gemini-2.5-flash` and `GCP_REGION=asia-northeast1` (Tokyo). Same code path, GA model, regional endpoint.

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
| `DefaultCredentialsError` | ADC not initialized — re-run the `gcloud auth application-default login --impersonate-service-account=…` command from step 4 |
| `Permission 'iam.serviceAccounts.getAccessToken' denied` | Your user is missing **Service Account Token Creator** on the `vertex-notebook` service account — fix in step 4 |
| `PermissionDenied: vertexai.models.get` | The `vertex-notebook` service account is missing the **Vertex AI User** role |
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

- **Why no JSON key on disk?** Per Google's IAM best-practices, downloaded service-account keys are a last-resort credential — long-lived, hard to rotate, easy to leak. ADC + impersonation issues short-lived tokens against the same service account, so audit logs and IAM bindings stay identical. The repo's `.gitignore` still excludes `*.json` (with a `!data/*.json` allowlist) as defense-in-depth in case anyone reverts to the key flow.
- **Free-trial credits expire after 90 days.** The notebooks cost roughly $0.10–0.50 per full run at Gemini Flash rates — well within free-tier headroom.
- **Rate limits.** First few invocations may rate-limit on a brand-new project. If you hit it, wait 60 seconds and rerun — Google raises quotas for verified accounts within minutes.
- **Regional model availability.** Not every Gemini model is live in every region. If `asia-northeast1` doesn't have your target model, switch `GCP_REGION` to `us-central1` for the experiment. Gemini 3.x preview models *only* serve from `global` — pointing at any specific region returns a 404.

## Watchouts for interviews

- **"Why service account, not API key?"** — Enterprise-grade. IAM-controlled, rotatable, revokable, auditable. API keys leak in logs and repos. Service accounts match how GCP customers actually deploy.
- **"And why ADC + impersonation instead of a downloaded JSON key?"** — Google's current best-practice doc treats downloaded keys as a last resort; orgs created post-2024-05-03 have key creation blocked by default. Impersonation issues short-lived tokens, leaves no static credential on disk, and still attributes Vertex AI calls to the same service-account principal in audit logs. It's the pattern that survives a real security review.
- **"Why `asia-northeast1`?"** — Data residency for Japan customers. Latency local to the Tokyo region. Matches the procurement posture of JP enterprises.
- **"How would you scale this to a real customer?"** — Replace the in-memory state with Firestore; replace synchronous `graph.invoke()` with LangGraph's streaming; add guardrails around the Escalator handoff (e.g. Cloud Tasks with a human reviewer). Happy to whiteboard the production architecture on request.
- **"Why default to a 3.x preview model if the demo is about JP residency?"** — The demo bundles both. Default is `gemini-3.1-flash-lite-preview` (cheapest 3.x, fits free-trial budget); one env-var flip reverts to `gemini-2.5-flash` + `asia-northeast1` for the residency story. Notebook 02's `RUN_MODEL_COMPARISON=1` cell sweeps both back-to-back.
