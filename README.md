# RiskGate

RiskGate estimates the defect risk of a GitHub commit and either completes triage automatically or routes it for human code review. It combines a logistic regression model trained on commit size features, a local Chroma index of code-review guides, and a LangGraph agent served by FastAPI behind a Streamlit interface. Tasks and review decisions are stored in MongoDB, and approved human-review tasks can open a GitHub issue.

```mermaid
flowchart LR
    Browser["Browser"] --> Streamlit["Streamlit (:8501)"]

    subgraph Backend["Backend"]
        FastAPI["FastAPI (:8000)"] --> Agent["LangGraph agent"]
        FastAPI --> PredictEndpoint["POST /predict"]
        Agent --> PredictTool["Prediction tool"]
        Agent --> RetrievalTool["Retrieval tool"]
        Agent --> IssueTool["GitHub issue tool"]
        PredictTool -->|HTTP| PredictEndpoint
        PredictEndpoint --> ModelFile[("Model file")]
        RetrievalTool --> ChromaIndex[("Chroma index")]
    end

    Streamlit --> FastAPI
    FastAPI --> MongoDB[("MongoDB")]
    Agent --> LLM["Hosted LLM"]
    PredictEndpoint --> GitHubAPI["GitHub API"]
    IssueTool --> GitHubAPI
```

## Run with Docker

Prerequisites: Docker Desktop (with Docker Compose).

1. Copy the example environment file:

```bash
cp .env.example .env
```

2. Edit `.env` as needed. No credentials are required to start the application:

| Variable | Status | Behaviour when unset |
| --- | --- | --- |
| `LLM_PROVIDER`, `LLM_MODEL`, and the matching API key (`GOOGLE_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`) | Optional | Without an API key or without `LLM_MODEL`, the backend runs in fixed-rule fallback mode and makes no hosted LLM calls. |
| `GITHUB_TOKEN` (and `GITHUB_ISSUE_REPO`) | Optional | GitHub issue creation is skipped. When used, create a fine-grained token with `Issues: Read and write` permission scoped only to `GITHUB_ISSUE_REPO` (default `angelli1210/riskgate-demo`). |
| `REVIEWER_TOKEN` | Required once `GITHUB_TOKEN` is set | Must be sent in the `X-Reviewer-Token` header on `POST /approve`. |
| `JUDGE_THRESHOLD`, `RAG_CONFIG`, `DOCKERHUB_USER`, `TAG` | Optional | Defaults are `0.5`, `small`, `angel1028`, and `latest`. |
| `CHROMA_MODEL_DIR` | Local dev only | Leave blank in Docker so the container uses the preloaded model cache. |

3. Start the stack. To pull the published images (`angel1028/riskgate-backend` and `angel1028/riskgate-frontend`):

```bash
docker compose up
```

To build the images locally instead:

```bash
docker compose up --build
```

4. Open the web UI at `http://localhost:8501`. The FastAPI interactive docs are at `http://localhost:8000/docs`. Both ports are bound to `127.0.0.1` on purpose so the API, task endpoints, and review UI are not exposed on the local network.

5. Stop the containers:

```bash
docker compose down
```

Stop the containers and delete the MongoDB data volume:

```bash
docker compose down -v
```

### Example requests to try

Try these prompts in the Streamlit UI (or via `POST /agent`):

- Low-risk commit: `https://github.com/apache/kafka/commit/6eacc0de303e4d29e083b89c1f53615c1dfa291e`
- High-risk commit: `https://github.com/apache/cassandra/commit/37f5175935a37ce2c005335c2f486efb827b6eba`
- Document question: `What should a code reviewer look for during a code review according to Google Engineering Practices?`

## API

| Method and path | Description |
| --- | --- |
| `GET /health` | Service health check. |
| `POST /predict` | Scores commit risk from a GitHub commit URL or the five change-size features and returns raw probability, calibrated probability, and risk zone. |
| `POST /ask` | Answers a code-review question using passages retrieved from the local Chroma index. |
| `POST /agent` | Runs the LangGraph agent on a commit review or document question and stores any review task in MongoDB. |
| `GET /tasks` | Lists stored triage tasks. |
| `GET /tasks/{id}` | Returns a single task and its decision record by ID. |
| `POST /approve` | Approves a pending review task (requires `X-Reviewer-Token` when `GITHUB_TOKEN` is set) and opens a GitHub issue if enabled. |

Example `POST /predict` request using a GitHub commit URL (alternatively, pass the five size features as `{"features": {"la": 199, "ld": 1, "nf": 2, "nd": 1, "ns": 2}}`):

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"commit_url": "https://github.com/apache/hbase/commit/05c1309b3c4ef5eb2634a84339f608fc4e694318"}'
```

Example response (shortened):

```json
{
  "commit": {
    "repo": "apache/hbase",
    "sha": "05c1309b3c4ef5eb2634a84339f608fc4e694318",
    "message": "HBASE-15243 Utilize the lowest seek value when all Filters in MUST_PASS_ONE FilterList return SEEK_NEXT_USING_HINT",
    "author_date": "2016-03-07T23:41:06Z",
    "html_url": "https://github.com/apache/hbase/commit/05c1309b3c4ef5eb2634a84339f608fc4e694318"
  },
  "risk_raw": 0.7713839634551605,
  "risk_calibrated": 0.6159099076059444,
  "zone": "gray",
  "top_factors": [
    {
      "feature": "la",
      "value": 199.0,
      "percentile": 82.8,
      "contribution": 0.9125826091602539,
      "direction": "raises"
    },
    {
      "feature": "ns",
      "value": 2.0,
      "percentile": 83.0,
      "contribution": 0.5001580003154436,
      "direction": "raises"
    },
    ...
  ],
  "in_scope": true,
  "warnings": [],
  ...
}
```

### How decisions are made

- **High zone**: always assigned to a human reviewer.
- **Low zone**: completes automatically without human review or approval.
- **Gray zone**: evaluated by an LLM judge (against `JUDGE_THRESHOLD`, default `0.5`) that can only add a human review; without an LLM key or `LLM_MODEL`, a fixed-rule fallback is used.
- **Issue creation**: approving a task creates exactly one GitHub issue per task (when `GITHUB_TOKEN` is set); repeated approvals do not open duplicate issues.

## Model and data

- **Dataset**: ApacheJIT (Keshavarz and Nagappan, MSR 2022). The dataset is not redistributed in this repository; see `data/SOURCE.md` for details.
- **Model**: Logistic regression on five change-size features (`la`: lines added, `ld`: lines deleted, `nf`: modified files, `nd`: number of distinct names of the immediate parent folders, `ns`: number of distinct top-level folders).
- **Split**: Trained on commits from 2010–2014 and calibrated on 2015–2016. The years 2017–2019 are not used.
- **Scope**: Because the model was trained on 12 Apache Java projects, its calibrated probabilities may not hold on other languages or repositories.

## Development

Requires Python 3.12. Create a virtual environment, then install `requirements.txt`, `backend/requirements*.txt`, and `pytest`:

```bash
pip install -r requirements.txt -r backend/requirements.txt -r backend/requirements-rag.txt pytest
```

Set `CHROMA_MODEL_DIR` if you want to keep the Chroma embedding model outside your home folder during local development.

Run the test suite:

```bash
pytest tests
```

Rebuild the code-review documents and Chroma vector index:

```bash
python scripts/fetch_rag_docs.py
python backend/rag_index.py --build
```

Run the retrieval evaluation (add `--answers` to evaluate generated answers; `--answers` requires an LLM API key and `LLM_MODEL`):

```bash
python eval/rag_eval.py
python eval/rag_eval.py --answers
```

### Repository layout

| Directory | Contents |
| --- | --- |
| `backend/` | FastAPI app, LangGraph agent, Chroma index builder (`rag_index.py`), RAG documents (`rag_docs/`), and backend `Dockerfile`. |
| `data/` | Dataset provenance and download notes (`SOURCE.md`). |
| `docs/` | Project documentation. |
| `eval/` | Retrieval and answer evaluation script (`rag_eval.py`). |
| `frontend/` | Streamlit web UI and frontend `Dockerfile`. |
| `models/` | Saved logistic regression model bundle (`riskgate_model.joblib`). |
| `notebooks/` | Data analysis, training, and calibration notebooks. |
| `papers/` | Reference papers. |
| `research/` | Research notes and experiment artefacts. |
| `scripts/` | Helper scripts, including document fetching (`fetch_rag_docs.py`). |
| `tests/` | Automated tests (`pytest tests`). |

## Document licences

The indexed code-review documents come from:

- **Google Engineering Practices** — CC-BY 3.0
- **OWASP Code Review Guide** — CC-BY-SA 4.0

Source URLs and content hashes are recorded in `backend/rag_docs/SOURCES.json`.

## Known limitations

- The risk model uses only five change-size features and does not inspect code content or author history.
- Training labels come from SZZ in ApacheJIT, which introduces labelling noise.
- The gray-zone judge threshold (`0.5`) is not calibrated.
- The local RAG index contains English documents only.
- Commit lookup works on public GitHub commits only and is limited to 60 GitHub API requests per hour without a `GITHUB_TOKEN`.
- Although the LLM judge and LLM answers treat commit messages and retrieved documents as untrusted text, LLM output can still be wrong, so the risk zone and approval rule are decided in code.
