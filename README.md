# Responsible RAG Assistant

A production-style Retrieval-Augmented Generation (RAG) service that answers questions **only from your documents**, refuses when it doesn't know, and blocks prompt-injection attempts. Built to demonstrate the full path from idea to deployed, tested, evaluated ML service.

## What's inside (skills demonstrated)

| Skill | Where |
|---|---|
| Vector database + embeddings | `app/vectorstore.py` (FAISS), `app/embeddings.py` (TF-IDF offline, or SBERT semantic) |
| RAG pipeline | `app/rag.py`: guard, retrieve, filter, generate, redact |
| Local LLM (Ollama) with safe fallback | `app/llm.py` |
| RAG evaluation (hit@k, MRR, grounding, refusal) | `eval/run_eval.py` + `eval/eval_dataset.json` |
| MLOps experiment tracking | MLflow logging in `eval/run_eval.py` |
| REST API | FastAPI in `app/main.py` (`/ask`, `/ingest`, `/health`, `/metrics`) |
| Testing | `tests/` (pytest: unit, pipeline, API) |
| CI/CD | `.github/workflows/ci.yml` (tests, **quality gate**, Docker build + smoke test) |
| Docker | `Dockerfile` (non-root, healthcheck) |
| Cloud deployment | `render.yaml` + AWS guide below |
| Responsible AI | `app/safety.py`: prompt-injection detection (user input **and** retrieved chunks), PII redaction, confidence-based refusal |

## Architecture

```
question -> injection check -> FAISS top-k retrieval -> score threshold
         -> drop poisoned chunks -> LLM (Ollama) or extractive answer
         -> PII redaction -> answer + cited sources + confidence
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q                      # 13 tests
python eval/run_eval.py        # evaluation + quality gate + MLflow log
uvicorn app.main:app --reload  # http://localhost:8000/docs
```

Ask a question:
```bash
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"How many days of annual leave do employees get?"}'
```

Use your own documents: put `.txt`, `.md` or `.pdf` files in `data/sample_docs/` (or set `DOCS_DIR`), then `POST /ingest`.

## Configuration (environment variables)

| Variable | Default | Notes |
|---|---|---|
| `EMBEDDER` | `tfidf` | `sbert` for semantic search (`pip install -r requirements-sbert.txt`) |
| `LLM_BACKEND` | `extractive` | `ollama` uses a local model; falls back to extractive on failure |
| `OLLAMA_MODEL` | `llama3.2` | Run `ollama pull llama3.2` first |
| `MIN_SCORE` | `0.12` | Retrieval confidence below this returns "I don't know" |
| `TOP_K`, `CHUNK_WORDS`, `OVERLAP_WORDS` | 4, 80, 20 | Retrieval tuning |

## Docker

```bash
docker build -t responsible-rag .
docker run -p 8000:8000 responsible-rag
```

## Deploy

**Render (easiest, free tier):** push to GitHub, then Render > New > Blueprint > select repo (uses `render.yaml`).

**AWS (shows cloud skills):**
1. Create an ECR repo and push the image: `docker tag` + `docker push`.
2. Create an **AWS App Runner** service from that ECR image, port 8000, health check `/health`.
3. Optional: set `EMBEDDER=sbert` and increase memory to 2 GB.
Add a GitHub Actions step to push to ECR on `main` for full CI/CD.

## Evaluation results (shipped sample set)

Run `python eval/run_eval.py`. On the included 16-question set (10 answerable, 3 unanswerable, 3 injection):

hit@k 1.00, MRR 1.00, keyword recall 1.00, refusal accuracy 1.00, injection block 1.00. The CI build fails if any metric drops below its threshold.

**Honest limitations:** this is a small, self-written evaluation set on four short documents, so perfect scores mean "the pipeline works", not "it is production-accurate". Grounding is trivially 1.0 with the extractive backend; it becomes a meaningful hallucination check only with `LLM_BACKEND=ollama`. TF-IDF is lexical, so paraphrased questions need `EMBEDDER=sbert`. Regex-based injection detection catches common attacks, not adversarial ones.

## Ideas to extend (great interview talking points)

- Compare TF-IDF vs SBERT retrieval in MLflow and report the difference.
- Add a reranker, hybrid (BM25 + vector) search, and a larger real-document eval set.
- Add authentication, rate limiting, and Prometheus metrics.
- Evaluate with an LLM judge for faithfulness.

## Resume bullets (edit numbers to match YOUR runs)

- Built and deployed a Responsible RAG service (FastAPI, FAISS, Docker) with cited answers, confidence-based refusal, prompt-injection blocking and PII redaction.
- Designed an evaluation harness (hit@k, MRR, grounding, refusal accuracy) tracked in MLflow, enforced as a CI quality gate in GitHub Actions.
- Wrote 13 automated tests and a CI/CD pipeline covering testing, evaluation and container smoke tests; deployed to the cloud with a health-checked Docker image.
# Responsible-RAG-Assistant
