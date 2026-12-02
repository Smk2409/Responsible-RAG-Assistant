"""FastAPI service exposing the RAG pipeline."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .rag import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("rag")


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipeline = RAGPipeline()
    pipeline.load_or_build()
    app.state.pipeline = pipeline
    log.info("Pipeline ready=%s", pipeline.ready)
    yield


app = FastAPI(title="Responsible RAG Assistant", version="1.0.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "index_ready": app.state.pipeline.ready}


@app.post("/ingest")
def ingest():
    try:
        n = app.state.pipeline.build()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"chunks_indexed": n}


@app.post("/ask")
def ask(req: AskRequest):
    try:
        result = app.state.pipeline.ask(req.question, req.top_k)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    log.info("ask status=%s latency_ms=%s", result["status"], result["latency_ms"])
    return result


@app.get("/metrics")
def metrics():
    return app.state.pipeline.stats
