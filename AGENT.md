# AGENT.md

## Objective
Build and maintain a Python-based RAG agent backend where FastAPI is used only for ingestion and the agent runtime interface is A2A server based. The agent now includes **agentic capabilities** with LLM-as-Judge for quality evaluation and iterative refinement.

## Scope
- Implement PDF ingestion and retrieval workflows in Python.
- Implement semantic search retrieval optimized for RAG (query embedding, vector search, and relevance-first context return).
- **Implement agentic RAG flow with LLM-as-Judge evaluation and iterative refinement.**
- Expose ingestion functionality via REST endpoints using FastAPI.
- Expose agent/query interaction through A2A server contracts.
- Keep code modular so ingestion, chunking, embeddings, and vector DB operations are independently testable.

## Technical Direction
- Runtime: Python 3.11+
- Web framework (ingestion only): FastAPI
- ASGI server: Uvicorn
- Validation: Pydantic models for request/response contracts
- Vector DB: Qdrant client from Python
- Retrieval model: semantic vector search as the default retrieval path for RAG context assembly
- **Agent Framework: LangGraph for stateful agentic workflows**
- **LLM Provider: OpenAI (configurable model)**

## Baseline API Shape
- `GET /health` for liveness
- `POST /ingest/pdf` to ingest one or many PDF documents
- No FastAPI query/retrieval endpoints; query and orchestration are handled through the A2A server interface
- A2A message contracts should remain stable and be versioned when changed

## Agentic Flow Architecture

### State Graph Nodes
1. **plan_retrieval**: Optimize query for semantic search
2. **retrieve_once**: Perform vector search with optimized query
3. **compose_answer**: Generate answer from retrieved context
4. **judge_response**: LLM evaluates answer quality (PASS/REFINE/IRRELEVANT)
5. **refine_query**: Apply query refinement strategies when needed

### Judge Verdicts
- **PASS**: Answer is accurate, grounded, and complete → Return to user
- **REFINE**: Answer has fixable issues → Refine query and retry (max 2 iterations)
- **IRRELEVANT**: Context insufficient → Inform user to rephrase

### Refinement Strategies
- **Iteration 1**: Adaptive strategy based on complexity detection
  - **Complex queries**: Query breakdown into sub-questions
  - **Simple queries**: Query rewriting for better clarity
- **Iteration 2**: Synonym expansion for varied terminology
- **Max Iterations**: 2 (prevents infinite loops)

### Complexity Detection
The agent automatically detects complex queries using:
- Multiple aspects ("relationship between", "and", "both")
- Multiple questions in one query
- Judge feedback indicators ("multiple aspects", "partially answers", "incomplete")

### State Schema
```python
class AgentState(TypedDict):
    user_query: str                          # Original question
    plan: NotRequired[RetrievalPlan | None]  # Retrieval plan
    final_results: NotRequired[list]         # Retrieved chunks
    current_answer: NotRequired[str | None]  # Generated answer
    judgement: NotRequired[str | None]       # Judge verdict
    feedback: NotRequired[str | None]        # Judge feedback
    refinement_count: NotRequired[int]       # Iteration counter
    structured_response: NotRequired[ResponseFormat | None]
```

## Implementation Notes
- Ingestion input format is PDF only.
- Use fixed-size chunking with overlap.
- Include metadata on each chunk (doc id, page, chunk index, source file).
- Use deterministic point IDs for idempotent upserts.
- Keep config in environment variables with sane defaults.
- Retrieval responses should return top-k chunks with metadata sufficient for citation/grounding.
- **Judge uses structured output (Pydantic) for consistent verdicts.**
- **Refinement feedback is incorporated into subsequent answer generation.**
- **Max 2 refinement iterations to balance quality and latency.**

## Configuration
- `OPENAI_API_KEY`: Required for LLM operations
- `OPENAI_MODEL`: Default `gpt-4o-mini` (use `gpt-4o` for better judge performance)
- Max iterations: 2 (configurable in `agent.py`)
- Retrieval top-k: 8 chunks
- Score threshold: 0.15

## Testing
Run the agentic flow test:
```bash
python test_agentic_flow.py
```

## Documentation
See `AGENTIC_FLOW.md` for detailed architecture, workflow examples, and implementation details.

## Change Policy
- Prefer small, reviewable commits.
- Document any API contract change in this file and in code docs.
- **Document any changes to judge prompts or refinement strategies.**
- **Track refinement success rates for continuous improvement.**
