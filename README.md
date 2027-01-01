# RiskGate

RiskGate estimates the defect risk of a GitHub commit and either finishes triage automatically or asks a human reviewer to inspect it.

Reviewers cannot look closely at every commit, and an agent that acts alone can be wrong. The question is when the agent must ask a person. This repository is one small, working answer to that question, for commits on GitHub.

![RiskGate result page for a high-risk commit that waits for human approval](docs/screenshot.png)

## How it decides

| Zone | Share of commits | Bug-inducing | What happens |
| --- | --- | --- | --- |
| High | 10.0% | 79.7% | Always goes to a human reviewer. |
| Gray | 38.5% | 45.3% | Uses a fixed rule for the upper part and an optional LLM judge for the rest. |
| Low | 51.5% | 12.4% | Finishes automatically without human review. |

*Shares and bug-inducing rates are from validation years 2015-2016.*

A fixed rule in code always sends the high zone and the upper part of the gray zone to a person. The cutoff is a raw score of `0.763518` or more, which is the top 15% of validation commits. In the rest of the gray zone, the LLM judge uses `JUDGE_THRESHOLD` (default `0.5`). It can only add a review. It cannot remove one. Without an LLM key or `LLM_MODEL`, the backend uses only the fixed rule.

When you set `GITHUB_TOKEN`, approving a task creates at most one GitHub issue. Repeated approvals do not open duplicates.

## Results

Training uses commits from 2010-2014, and validation uses 2015-2016. Score calibration and zone limits use the same 2015-2016 validation years, so **these numbers are not a final test**. Years 2017-2019 stay closed and unscored.

On 2015-2016, the raw score reaches 0.811 ROC AUC and 0.672 PR AUC. In time-ordered tuning (training to 2012, checking on 2013-2014), ROC AUC reached 0.781.

**The low zone still holds 20.0% of all bug-inducing commits**, and low-zone commits finish without review.

On 10 retrieval questions written for this project, the right section ranked first for 7 of 10 and appeared in the top 4 for 9 of 10. On a second set of 8 harder questions, retrieval was the weak part. For 3 questions, not all needed sections appeared in the top 4. For 1 question, the score limit refused a question even though retrieval found its section.

The comparison in `eval/llm_compare/summary.md` tests four hosted models on the first question set and on agent checks. All citations the models gave pointed to retrieved passages. One model (`gpt-6-luna`) has one full repeat only because of a usage limit.

## Architecture

FastAPI and Streamlit serve a logistic regression risk model, a local Chroma index of code-review guides, a LangGraph agent, MongoDB task storage, and optional GitHub issue creation.

```mermaid
flowchart TB
    Browser["Browser"] --> Streamlit["Streamlit (:8501)"]

    subgraph Backend["Backend"]
        FastAPI["FastAPI (:8000)"] --> Agent["LangGraph agent"]
        FastAPI --> PredictEndpoint["POST /predict"]
        Agent --> PredictTool["Predict"]
        Agent --> RetrievalTool["Retrieve"]
        Agent --> IssueTool["Issues"]
        PredictTool -->|internal API call| PredictEndpoint
        PredictEndpoint --> ModelFile[("Model file")]
        RetrievalTool --> ChromaIndex[("Chroma index")]
    end

    Streamlit --> FastAPI
    FastAPI --> MongoDB[("MongoDB")]
    Agent --> LLM["Hosted LLM"]
    PredictEndpoint --> GitHubAPI["GitHub API"]
    IssueTool --> GitHubAPI
```

The agent calls `POST /predict` instead of loading the model directly, so the agent and direct API users share one scoring code path. The web UI sends its requests to `POST /agent`.

## Run it

Prerequisite: Docker Desktop (with Docker Compose). The app starts without any key and pulls `angel1028/riskgate-backend` and `angel1028/riskgate-frontend`:

```bash
git clone https://github.com/angelli1210/RiskGate.git
cd RiskGate
docker compose up
```

The first start downloads the images, so it can take several minutes. Then open the web UI at `http://localhost:8501` and the FastAPI docs at `http://localhost:8000/docs`. Both ports bind to `127.0.0.1` so the app stays on your own computer. Try these prompts in the Streamlit UI (or via `POST /agent`):

- Low-risk commit: `https://github.com/apache/kafka/commit/6eacc0de303e4d29e083b89c1f53615c1dfa291e`
- High-risk commit: `https://github.com/apache/cassandra/commit/37f5175935a37ce2c005335c2f486efb827b6eba`
- Document question: `What should a code reviewer look for during a code review according to Google Engineering Practices?`

To add optional keys for a hosted LLM or GitHub issues, run `cp .env.example .env` and edit `.env`.

To build the images locally instead of pulling them, run `docker compose up --build`.

Stop the containers with `docker compose down`, or also delete the MongoDB data volume with `docker compose down -v`.

## Configuration

| Variable | Status | Behaviour |
| --- | --- | --- |
| `LLM_PROVIDER`, `LLM_MODEL`, and matching key (`GOOGLE_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`) | Optional | When unset, runs in fixed-rule fallback mode with no LLM calls. |
| `GITHUB_TOKEN`, `GITHUB_ISSUE_REPO` | Optional | Issue creation stays off until you set `GITHUB_TOKEN`. Use a fine-grained token (`Issues: Read and write`) for a repo you own; there is no public demo repo. |
| `REVIEWER_TOKEN` | Required with `GITHUB_TOKEN` | Send in the `X-Reviewer-Token` header on `POST /approve`. |
| `JUDGE_THRESHOLD`, `RAG_CONFIG`, `DOCKERHUB_USER`, `TAG` | Optional | Defaults: `0.5`, `small`, `angel1028`, `latest`. |
| `CHROMA_MODEL_DIR` | Local dev only | Leave blank in Docker to use the preloaded model cache. |

## API

| Method and path | Description |
| --- | --- |
| `GET /health` | Service health check. |
| `POST /predict` | Scores a GitHub commit URL or five size features; returns raw probability, calibrated probability, and risk zone. |
| `POST /ask` | Answers a code-review question from passages in the local Chroma index. |
| `POST /agent` | Runs the LangGraph agent on a commit or question and stores review tasks in MongoDB. |
| `GET /tasks` | Lists stored triage tasks. |
| `GET /tasks/{id}` | Returns one task and its decision record. |
| `POST /approve` | Approves a pending task (needs `X-Reviewer-Token` when you set `GITHUB_TOKEN`) and opens a GitHub issue if enabled. |

Example `POST /predict` request using a commit URL (or pass size features as `{"features": {"la": 199, "ld": 1, "nf": 2, "nd": 1, "ns": 2}}`):

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"commit_url": "https://github.com/apache/hbase/commit/05c1309b3c4ef5eb2634a84339f608fc4e694318"}'
```

Shortened response:

```json
{
  "commit": {"repo": "apache/hbase", "sha": "05c1309b3c4ef5eb2634a84339f608fc4e694318"},
  "risk_raw": 0.7713839634551605,
  "risk_calibrated": 0.6159099076059444,
  "zone": "gray",
  "top_factors": [
    {"feature": "la", "value": 199.0, "percentile": 82.8, "contribution": 0.9125826091602539, "direction": "raises"}
  ],
  "in_scope": true
}
```

## Model and data

- Dataset: ApacheJIT (Keshavarz and Nagappan, MSR 2022). This repository does not redistribute the dataset; see `data/SOURCE.md`.
- Model: Logistic regression on five change-size features (`la`: lines added, `ld`: lines deleted, `nf`: modified files, `nd`: number of distinct names of the immediate parent folders, `ns`: number of distinct top-level folders).
- Split: 2010-2014 training, 2015-2016 validation, 2017-2019 held out.
- Scope: 12 Apache Java projects.

## Development

Requires Python 3.12 in a virtual environment. Set `CHROMA_MODEL_DIR` if you want to keep the Chroma embedding model outside your home folder during local development.

Install dependencies and run the tests:

```bash
pip install -r requirements.txt -r backend/requirements.txt -r backend/requirements-rag.txt pytest
pytest tests
```

Rebuild the code-review documents and Chroma index:

```bash
python scripts/fetch_rag_docs.py
python backend/rag_index.py --build
```

Run the retrieval evaluation (`--answers` checks generated answers and requires an LLM API key and `LLM_MODEL`):

```bash
python eval/rag_eval.py
python eval/rag_eval.py --answers
```

### Repository layout

| Directory | Contents |
| --- | --- |
| `backend/` | FastAPI app, LangGraph agent, Chroma index builder (`rag_index.py`), RAG documents (`rag_docs/`), and backend `Dockerfile`. |
| `data/` | Dataset provenance and download notes (`SOURCE.md`). |
| `docs/` | Project documentation and screenshot. |
| `eval/` | `rag_eval.py`, `llm_compare.py`, `grade_page.py` (local page for blind grading), question files, and result folders. |
| `frontend/` | Streamlit web UI and frontend `Dockerfile`. |
| `models/` | Saved logistic regression model bundle (`riskgate_model.joblib`). |
| [`notebooks/`](notebooks/riskgate_notebook.ipynb) | One notebook with data preparation, analysis, model training, and calibration, including all outputs. |
| `scripts/` | Helper scripts, including document fetching (`fetch_rag_docs.py`). |
| `tests/` | Automated tests (`pytest tests`). |

## Limitations

- The risk model uses only five change-size features and does not inspect code content or author history. Because training covers 12 Apache Java projects, calibrated probabilities may not hold on other languages or repositories.
- Training labels come from SZZ in ApacheJIT, which introduces labelling noise.
- Reported metrics are validation results, not a final test (see Results).
- Low-zone commits skip review even though they hold 20.0% of all bug-inducing commits.
- The gray-zone judge threshold (`0.5`) is uncalibrated.
- The local RAG index holds English documents only, and two of its ten OWASP files (`methodology2.4.md`, `methodology2.5.md`) are identical.
- Commit lookup works on public GitHub commits only and hits a GitHub API limit of 60 requests per hour without `GITHUB_TOKEN`.
- The LLM judge and LLM answers treat commit messages and retrieved documents as untrusted text, yet LLM output can still be wrong. Code enforces the risk zone and approval rule.
- The app binds its ports to `127.0.0.1` for local use on your own computer. Running it on a server requires HTTPS and user accounts.

## Document licences

The indexed code-review documents come from:

- Google Engineering Practices (CC-BY 3.0)
- OWASP Code Review Guide (CC-BY-SA 4.0)

`backend/rag_docs/SOURCES.json` records source URLs and content hashes.
