# Sapphire Wellness Knowledge Agent

An A2A protocol-compliant wellness knowledge agent with a dedicated FastAPI ingestion service for PDF indexing.

## Features

- A2A server runtime for agent-to-agent interactions
- Ingestion-only FastAPI API for indexing PDF documents
- PDF chunking, embedding generation, and Qdrant upserts for semantic retrieval

## Prerequisites

- Python 3.11+
- OpenAI API key for embedding generation
- Qdrant instance for vector storage

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure environment variables in `.env`:
```
OPENAI_API_KEY=...
OPENAI_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=sapphire_wellness_knowledge
HOST=localhost
PORT=10001
```

## Running the Services

Start the A2A server:
```bash
python __main__.py
```

Start the ingestion API server:
```bash
python ingestion_api.py
```

## Ingestion Endpoint

- `GET /health`
- `POST /ingest/pdf` (async acknowledgement, returns `202 Accepted`)
  - Accepts `root_path` (recursive directory scan) and/or `file_paths` (explicit PDF files)
  - Returns `task_id` immediately
- `GET /ingest/status/{task_id}` to track ingestion status (`accepted`, `running`, `completed`, `failed`)

## Ingestion Strategy

- PDF-only ingestion.
- Extract text page-by-page from each PDF.
- Split text using `RecursiveCharacterTextSplitter` (`chunk_size=800`, `chunk_overlap=150`).
- Generate embeddings with OpenAI and upsert to Qdrant using deterministic point IDs.
- Store chunk metadata for grounding (`doc_id`, `source_path`, `source_file`, `topic`, `page`, `chunk_index`, `content_hash`).
- Generate and persist spaCy-based tags per chunk in metadata.

Example request:
```json
{
  "root_path": "C:/Work/Offering/digital-product-delivery-workshop/sapphire-fitconnect/document-repo"
}
```

## A2A Protocol

This agent implements the A2A protocol and can be called by other agents. It exposes:

- **Agent Card**: Available at `http://localhost:10001/.well-known/agent-card.json`
- **Skills**: `wellness_knowledge_qa` for grounded wellness Q&A over indexed documents
- **Capabilities**: Streaming responses, push notifications

## Architecture

```
sapphire-wellness-knowledge-agent/
|-- agent.py                # A2A agent implementation
|-- agent_executor.py       # A2A protocol executor
|-- __main__.py             # A2A server entry point
|-- ingestion_service.py    # PDF ingestion + Qdrant indexing logic
|-- ingestion_api.py        # FastAPI ingestion server
|-- requirements.txt        # Python dependencies
|-- .env                    # Configuration
`-- README.md               # This file
```
