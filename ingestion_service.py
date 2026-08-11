"""PDF ingestion service for indexing wellness knowledge into Qdrant."""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import spacy
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.http import models as qdrant_models

load_dotenv()
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionConfig:
    """Runtime configuration for PDF ingestion."""

    collection_name: str = os.getenv("QDRANT_COLLECTION", "sapphire_wellness_knowledge")
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_api_key: str | None = os.getenv("QDRANT_API_KEY")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    chunk_size: int = int(os.getenv("INGEST_CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("INGEST_CHUNK_OVERLAP", "150"))
    upsert_batch_size: int = int(os.getenv("INGEST_UPSERT_BATCH_SIZE", "64"))
    spacy_model: str = os.getenv("SPACY_MODEL", "en_core_web_sm")
    max_tags_per_chunk: int = int(os.getenv("MAX_TAGS_PER_CHUNK", "8"))


class PDFIngestionService:
    """Indexes PDF documents into a vector collection for semantic retrieval."""

    def __init__(self, config: IngestionConfig | None = None) -> None:
        self.config = config or IngestionConfig()
        self._validate_chunking_config()
        self._validate_required_env()
        logger.info(
            "Initializing PDFIngestionService for collection=%s",
            self.config.collection_name,
        )

        self.embeddings = OpenAIEmbeddings(
            api_key=os.getenv("OPENAI_API_KEY"),
            model=self.config.embedding_model,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        self.nlp = spacy.load(self.config.spacy_model)
        self.qdrant = QdrantClient(
            url=self.config.qdrant_url,
            api_key=self.config.qdrant_api_key,
        )
        self._ensure_collection()
        self._ensure_payload_indexes()
        logger.info("PDFIngestionService initialization complete")

    def ingest_pdfs(self, pdf_paths: list[Path]) -> dict[str, Any]:
        """Ingest PDF files and return a summary."""
        logger.info("Starting ingestion for %s PDF files", len(pdf_paths))
        summary: dict[str, Any] = {
            "collection": self.config.collection_name,
            "files_scanned": len(pdf_paths),
            "files_indexed": 0,
            "files_skipped": 0,
            "chunks_indexed": 0,
            "errors": [],
        }

        for pdf_path in pdf_paths:
            try:
                logger.info("Processing file: %s", pdf_path)
                pages = self._extract_pages(pdf_path)
                chunk_payloads = self._build_chunk_payloads(pdf_path, pages)
                if not chunk_payloads:
                    logger.warning("No extractable chunks found in file: %s", pdf_path)
                    summary["files_skipped"] += 1
                    continue

                logger.info(
                    "Embedding and indexing %s chunks from file: %s",
                    len(chunk_payloads),
                    pdf_path,
                )
                vectors = self.embeddings.embed_documents(
                    [payload["text"] for payload in chunk_payloads]
                )
                points = [
                    qdrant_models.PointStruct(
                        id=payload["point_id"],
                        vector=vector,
                        payload=payload,
                    )
                    for payload, vector in zip(chunk_payloads, vectors, strict=True)
                ]
                self._upsert_points(points)
                summary["files_indexed"] += 1
                summary["chunks_indexed"] += len(points)
                logger.info("Indexed file successfully: %s", pdf_path)
            except Exception as exc:  # pragma: no cover - runtime safety
                logger.exception("Failed to process file: %s", pdf_path)
                summary["errors"].append({"file": str(pdf_path), "error": str(exc)})

        logger.info(
            "Ingestion completed. indexed=%s skipped=%s chunks=%s errors=%s",
            summary["files_indexed"],
            summary["files_skipped"],
            summary["chunks_indexed"],
            len(summary["errors"]),
        )
        return summary

    def semantic_search(
        self,
        query: str,
        top_k: int = 5,
        topic: str | None = None,
        tags: list[str] | None = None,
        score_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run semantic vector search against the Qdrant collection."""
        logger.info(
            "Running semantic search top_k=%s topic=%s tags=%s",
            top_k,
            topic,
            tags,
        )
        query_vector = self.embeddings.embed_query(query)
        query_filter = self._build_search_filter(topic=topic, tags=tags or [])

        search_points = self._search_points(
            query_vector=query_vector,
            query_filter=query_filter,
            top_k=top_k,
            score_threshold=score_threshold,
        )

        matches: list[dict[str, Any]] = []
        for point in search_points:
            payload = point.payload or {}
            matches.append(
                {
                    "id": str(point.id),
                    "score": point.score,
                    "text": payload.get("text"),
                    "metadata": {
                        "topic": payload.get("topic"),
                        "tags": payload.get("tags", []),
                        "source_file": payload.get("source_file"),
                        "source_path": payload.get("source_path"),
                        "page": payload.get("page"),
                        "chunk_index": payload.get("chunk_index"),
                    },
                }
            )

        return {
            "collection": self.config.collection_name,
            "query": query,
            "top_k": top_k,
            "result_count": len(matches),
            "matches": matches,
        }

    def _search_points(
        self,
        query_vector: list[float],
        query_filter: qdrant_models.Filter | None,
        top_k: int,
        score_threshold: float | None,
    ) -> list[Any]:
        """Search points with compatibility across qdrant-client versions."""
        if hasattr(self.qdrant, "search"):
            return self.qdrant.search(
                collection_name=self.config.collection_name,
                query_vector=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
                score_threshold=score_threshold,
            )

        result = self.qdrant.query_points(
            collection_name=self.config.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            score_threshold=score_threshold,
        )
        return list(result.points)

    def _validate_chunking_config(self) -> None:
        if self.config.chunk_size <= 0:
            raise ValueError("INGEST_CHUNK_SIZE must be greater than 0")
        if self.config.chunk_overlap < 0:
            raise ValueError("INGEST_CHUNK_OVERLAP cannot be negative")
        if self.config.chunk_overlap >= self.config.chunk_size:
            raise ValueError("INGEST_CHUNK_OVERLAP must be smaller than INGEST_CHUNK_SIZE")

    def _ensure_collection(self) -> None:
        if self.qdrant.collection_exists(self.config.collection_name):
            logger.info("Qdrant collection exists: %s", self.config.collection_name)
            return

        vector_size = len(self.embeddings.embed_query("health and wellness"))
        logger.info(
            "Creating Qdrant collection=%s vector_size=%s",
            self.config.collection_name,
            vector_size,
        )
        self.qdrant.create_collection(
            collection_name=self.config.collection_name,
            vectors_config=qdrant_models.VectorParams(
                size=vector_size,
                distance=qdrant_models.Distance.COSINE,
            ),
        )

    def _ensure_payload_indexes(self) -> None:
        collection_info = self.qdrant.get_collection(self.config.collection_name)
        payload_schema = collection_info.payload_schema or {}
        existing_indexes = set(payload_schema.keys())
        index_specs: list[tuple[str, qdrant_models.PayloadSchemaType]] = [
            ("topic", qdrant_models.PayloadSchemaType.KEYWORD),
            ("tags", qdrant_models.PayloadSchemaType.KEYWORD),
            ("source_type", qdrant_models.PayloadSchemaType.KEYWORD),
            ("doc_id", qdrant_models.PayloadSchemaType.KEYWORD),
            ("source_file", qdrant_models.PayloadSchemaType.KEYWORD),
            ("source_path", qdrant_models.PayloadSchemaType.KEYWORD),
            ("page", qdrant_models.PayloadSchemaType.INTEGER),
            ("chunk_index", qdrant_models.PayloadSchemaType.INTEGER),
            ("content_hash", qdrant_models.PayloadSchemaType.KEYWORD),
        ]

        for field_name, field_schema in index_specs:
            if field_name in existing_indexes:
                logger.debug("Payload index already exists for field=%s", field_name)
                continue
            logger.debug("Ensuring payload index field=%s schema=%s", field_name, field_schema)
            self.qdrant.create_payload_index(
                collection_name=self.config.collection_name,
                field_name=field_name,
                field_schema=field_schema,
                wait=False,
            )

    @staticmethod
    def _validate_required_env() -> None:
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError(
                "OPENAI_API_KEY is not set. Add it to the environment or .env file."
            )

    def _extract_pages(self, pdf_path: Path) -> list[tuple[int, str]]:
        reader = PdfReader(str(pdf_path))
        pages: list[tuple[int, str]] = []
        for page_number, page in enumerate(reader.pages, start=0):
            raw_text = page.extract_text() or ""
            text = self._normalize_whitespace(raw_text)
            if text:
                pages.append((page_number, text))
        logger.info("Extracted %s non-empty pages from %s", len(pages), pdf_path)
        return pages

    def _build_chunk_payloads(
        self, pdf_path: Path, pages: list[tuple[int, str]]
    ) -> list[dict[str, Any]]:
        topic = pdf_path.parent.name
        payloads: list[dict[str, Any]] = []
        for page_number, page_text in pages:
            page_chunks = self._chunk_text(page_text)
            for chunk_index, chunk in enumerate(page_chunks):
                content_hash = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
                point_id = self._build_point_id(
                    source_path=pdf_path,
                    page_number=page_number,
                    chunk_index=chunk_index,
                    content_hash=content_hash,
                )
                payloads.append(
                    {
                        "point_id": point_id,
                        "doc_id": hashlib.sha256(
                            str(pdf_path).encode("utf-8")
                        ).hexdigest(),
                        "source_path": str(pdf_path),
                        "source_file": pdf_path.name,
                        "source_type": "pdf",
                        "topic": topic,
                        "page": page_number,
                        "chunk_index": chunk_index,
                        "content_hash": content_hash,
                        "tags": self._extract_tags(chunk),
                        "text": chunk,
                    }
                )
        logger.info("Built %s chunks for %s", len(payloads), pdf_path)
        return payloads

    def _upsert_points(self, points: list[qdrant_models.PointStruct]) -> None:
        batch_size = self.config.upsert_batch_size
        for start_index in range(0, len(points), batch_size):
            end_index = start_index + batch_size
            logger.debug(
                "Upserting points batch start=%s end=%s total=%s",
                start_index,
                min(end_index, len(points)),
                len(points),
            )
            self.qdrant.upsert(
                collection_name=self.config.collection_name,
                points=points[start_index:end_index],
                wait=True,
            )

    @staticmethod
    def _build_search_filter(
        topic: str | None, tags: list[str]
    ) -> qdrant_models.Filter | None:
        must_conditions: list[qdrant_models.FieldCondition] = []
        if topic:
            must_conditions.append(
                qdrant_models.FieldCondition(
                    key="topic",
                    match=qdrant_models.MatchValue(value=topic),
                )
            )
        for tag in tags:
            must_conditions.append(
                qdrant_models.FieldCondition(
                    key="tags",
                    match=qdrant_models.MatchValue(value=tag),
                )
            )
        if not must_conditions:
            return None
        return qdrant_models.Filter(must=must_conditions)

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        return " ".join(text.split())

    def _chunk_text(self, text: str) -> list[str]:
        return self.splitter.split_text(text)

    def _extract_tags(self, text: str) -> list[str]:
        doc = self.nlp(text)
        tags: list[str] = []
        seen: set[str] = set()

        for ent in doc.ents:
            candidate = ent.text.strip().lower()
            if len(candidate) < 3 or candidate in seen:
                continue
            seen.add(candidate)
            tags.append(candidate)
            if len(tags) >= self.config.max_tags_per_chunk:
                return tags

        for token in doc:
            if token.is_stop or token.is_punct or token.like_num:
                continue
            if token.pos_ not in {"NOUN", "PROPN"}:
                continue
            candidate = token.lemma_.strip().lower()
            if len(candidate) < 3 or candidate in seen:
                continue
            seen.add(candidate)
            tags.append(candidate)
            if len(tags) >= self.config.max_tags_per_chunk:
                break

        return tags

    @staticmethod
    def _build_point_id(
        source_path: Path, page_number: int, chunk_index: int, content_hash: str
    ) -> str:
        raw_id = f"{source_path}|{page_number}|{chunk_index}|{content_hash}"
        return str(uuid5(NAMESPACE_URL, raw_id))
