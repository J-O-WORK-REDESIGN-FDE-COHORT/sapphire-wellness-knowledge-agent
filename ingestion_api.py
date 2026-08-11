"""FastAPI app for ingestion-only endpoints."""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from ingestion_service import PDFIngestionService

logger = logging.getLogger(__name__)


class IngestPDFRequest(BaseModel):
    """Request payload for PDF ingestion."""

    root_path: str | None = Field(
        default=None,
        description="Directory path to recursively scan for PDF files.",
    )
    file_paths: list[str] = Field(
        default_factory=list,
        description="Explicit PDF file paths to ingest.",
    )

    @model_validator(mode="after")
    def validate_input(self) -> "IngestPDFRequest":
        if not self.root_path and not self.file_paths:
            raise ValueError("Provide either root_path or file_paths.")
        return self


class SemanticSearchRequest(BaseModel):
    """Request payload for semantic search."""

    query: str = Field(..., min_length=1, description="Natural language search query.")
    top_k: int = Field(default=5, ge=1, le=50)
    topic: str | None = Field(default=None, description="Optional topic filter.")
    tags: list[str] = Field(
        default_factory=list,
        description="Optional tags filter; all provided tags must match.",
    )
    score_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional minimum similarity score.",
    )


app = FastAPI(
    title="Sapphire Wellness Ingestion API",
    version="1.0.0",
    description="Ingestion-only FastAPI service for PDF indexing.",
)

INGESTION_TASKS: dict[str, dict] = {}


@lru_cache(maxsize=1)
def get_ingestion_service() -> PDFIngestionService:
    return PDFIngestionService()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest/pdf", status_code=202)
async def ingest_pdf(request: IngestPDFRequest) -> dict:
    task_id = str(uuid4())
    now = datetime.now(timezone.utc).isoformat()
    INGESTION_TASKS[task_id] = {
        "task_id": task_id,
        "status": "accepted",
        "created_at": now,
        "updated_at": now,
        "files_scanned": 0,
        "request": request.model_dump(),
        "result": None,
        "error": None,
    }
    logger.info("Accepted ingestion task %s", task_id)
    asyncio.create_task(_run_ingestion_task(task_id, request))
    return {
        "task_id": task_id,
        "status": "accepted",
        "message": "Ingestion started.",
        "status_endpoint": f"/ingest/status/{task_id}",
    }


@app.get("/ingest/status/{task_id}")
async def get_ingest_status(task_id: str) -> dict:
    task = INGESTION_TASKS.get(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task not found: {task_id}")
    return task


@app.post("/search/semantic")
async def semantic_search(request: SemanticSearchRequest) -> dict:
    return await asyncio.to_thread(_semantic_search_sync, request)


async def _run_ingestion_task(task_id: str, request: IngestPDFRequest) -> None:
    INGESTION_TASKS[task_id]["status"] = "running"
    INGESTION_TASKS[task_id]["updated_at"] = datetime.now(timezone.utc).isoformat()
    logger.info("Running ingestion task %s", task_id)
    try:
        pdf_paths = await asyncio.to_thread(_resolve_pdf_paths, request)
        if not pdf_paths:
            raise ValueError("No PDF files found to ingest.")
        INGESTION_TASKS[task_id]["files_scanned"] = len(pdf_paths)
        result = await asyncio.to_thread(_ingest_sync, pdf_paths)
        INGESTION_TASKS[task_id]["status"] = "completed"
        INGESTION_TASKS[task_id]["result"] = result
        INGESTION_TASKS[task_id]["updated_at"] = datetime.now(timezone.utc).isoformat()
        logger.info("Completed ingestion task %s", task_id)
    except Exception as exc:  # pragma: no cover - runtime safety
        INGESTION_TASKS[task_id]["status"] = "failed"
        INGESTION_TASKS[task_id]["error"] = str(exc)
        INGESTION_TASKS[task_id]["updated_at"] = datetime.now(timezone.utc).isoformat()
        logger.exception("Ingestion task %s failed", task_id)


def _ingest_sync(pdf_paths: list[Path]) -> dict:
    service = get_ingestion_service()
    return service.ingest_pdfs(pdf_paths)


def _semantic_search_sync(request: SemanticSearchRequest) -> dict:
    service = get_ingestion_service()
    return service.semantic_search(
        query=request.query,
        top_k=request.top_k,
        topic=request.topic,
        tags=request.tags,
        score_threshold=request.score_threshold,
    )


def _resolve_pdf_paths(request: IngestPDFRequest) -> list[Path]:
    discovered: list[Path] = []
    if request.root_path:
        root = Path(request.root_path).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"root_path is not a valid directory: {root}",
            )
        discovered.extend(root.rglob("*.pdf"))

    for file_path in request.file_paths:
        path = Path(file_path).expanduser().resolve()
        if not path.exists() or not path.is_file():
            raise HTTPException(status_code=400, detail=f"Invalid file path: {path}")
        if path.suffix.lower() != ".pdf":
            raise HTTPException(status_code=400, detail=f"Not a PDF file: {path}")
        discovered.append(path)

    deduplicated = sorted(set(discovered), key=lambda value: str(value))
    return deduplicated


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    uvicorn.run(
        "ingestion_api:app",
        host=os.getenv("INGEST_HOST", "0.0.0.0"),
        port=int(os.getenv("INGEST_PORT", "9094")),
        reload=False,
    )
