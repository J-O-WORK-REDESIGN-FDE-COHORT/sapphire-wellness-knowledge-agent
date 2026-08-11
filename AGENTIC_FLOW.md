# Agentic RAG Flow with LLM-as-Judge

## Overview

This implementation adds **agency** to the RAG (Retrieval-Augmented Generation) system by incorporating an LLM-as-Judge evaluation loop. The agent can now assess the quality of its own answers and iteratively refine them when needed.

## Architecture

### State Graph Flow

```
┌─────────────────┐
│ plan_retrieval  │  ← Entry point: Optimize query for semantic search
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ retrieve_once   │  ← Perform vector search with optimized query
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ compose_answer  │  ← Generate answer from retrieved context
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ judge_response  │  ← LLM evaluates answer quality
└────────┬────────┘
         │
         ▼
    [Routing Decision]
         │
    ┌────┴────┬──────────┬─────────────┐
    │         │          │             │
    ▼         ▼          ▼             ▼
  PASS    IRRELEVANT  REFINE    MAX_ITERATIONS
    │         │          │             │
    ▼         ▼          ▼             ▼
  [END]    [END]   refine_query ──►  [END]
                         │
                         └──► retrieve_once (loop back)
```

## Key Components

### 1. Judge Schema (`JudgeVerdict`)

```python
class JudgeVerdict(BaseModel):
    judgement: Literal["PASS", "REFINE", "IRRELEVANT"]
    feedback: str
```

**Verdicts:**
- **PASS**: Answer is accurate, grounded, and complete
- **REFINE**: Answer has fixable issues (hallucinations, gaps, inaccuracies)
- **IRRELEVANT**: Context doesn't contain sufficient information

### 2. Enhanced Agent State

```python
class AgentState(TypedDict):
    user_query: str                          # Original user question
    plan: NotRequired[RetrievalPlan | None]  # Retrieval plan
    final_results: NotRequired[list]         # Retrieved chunks
    current_answer: NotRequired[str | None]  # Generated answer
    judgement: NotRequired[str | None]       # Judge verdict
    feedback: NotRequired[str | None]        # Judge feedback
    refinement_count: NotRequired[int]       # Iteration counter
    structured_response: NotRequired[ResponseFormat | None]  # Final response
```

### 3. Judge Prompt

The judge evaluates answers based on:
- **Accuracy**: Claims supported by context
- **Completeness**: All aspects of question addressed
- **Grounding**: No hallucinations or unsupported claims
- **Relevance**: Context contains necessary information

### 4. Query Refinement Strategies

When `REFINE` verdict is given, the system intelligently selects strategies:

**Iteration 1: Adaptive Strategy**
- **Complex Query Detection**: Analyzes query and judge feedback for complexity indicators
  - Multiple aspects ("relationship between", "and", "both")
  - Judge feedback mentions ("multiple aspects", "partially answers", "incomplete")
- **If Complex**: Query Breakdown
  - Breaks question into 2-3 focused sub-questions
  - Each sub-question independently answerable
- **If Simple**: Query Rewriting
  - Rewrites for better clarity and searchability
  - Optimizes for semantic search

**Iteration 2: Synonym Expansion**
- Generates 3 alternative phrasings
- Uses different terminology to capture varied content

**Max Iterations: 2**
- After 2 refinement attempts, returns best available answer
- Prevents infinite loops

## Workflow Example

### Scenario 1: PASS (Successful Answer)

```
User Query: "What are the benefits of regular exercise?"
    ↓
Retrieval: Finds 8 relevant chunks about exercise benefits
    ↓
Answer: "Regular exercise provides cardiovascular benefits..."
    ↓
Judge: PASS - Answer is accurate and grounded
    ↓
Return: Final answer to user
```

### Scenario 2: REFINE with Simple Query (Query Rewriting)

```
User Query: "How does sleep affect blood glucose levels?"
    ↓
Retrieval: Finds general sleep information
    ↓
Answer: "Sleep is important for health..." (too general)
    ↓
Judge: REFINE - Missing specific blood glucose connection
Feedback: "Answer doesn't address blood glucose relationship"
    ↓
Complexity Check: Simple query (single relationship)
Strategy: Query Rewriting
    ↓
Refined Query: "sleep impact on blood glucose regulation and insulin sensitivity"
    ↓
Retrieval: Finds more specific chunks
    ↓
Answer: "Poor sleep increases insulin resistance..." (improved)
    ↓
Judge: PASS - Now addresses the specific relationship
    ↓
Return: Refined answer to user
```

### Scenario 2b: REFINE with Complex Query (Query Breakdown)

```
User Query: "What's the relationship between sleep quality, blood glucose, and exercise?"
    ↓
Retrieval: Finds mixed information
    ↓
Answer: "Sleep and exercise are important..." (incomplete)
    ↓
Judge: REFINE - Partially answers, missing connections
Feedback: "Answer addresses sleep and exercise separately but misses their combined effect on glucose"
    ↓
Complexity Check: Complex query (multiple relationships detected)
Strategy: Query Breakdown
    ↓
Sub-Questions:
1. "How does sleep quality affect blood glucose regulation?"
2. "How does exercise impact blood glucose levels?"
3. "What is the interaction between sleep and exercise on glucose control?"
    ↓
Retrieval: Finds specific information for each aspect
    ↓
Answer: "Sleep quality affects glucose through... Exercise impacts glucose by... Together, they..." (comprehensive)
    ↓
Judge: PASS - All aspects addressed with connections
    ↓
Return: Complete answer to user
```

### Scenario 3: IRRELEVANT (Insufficient Context)

```
User Query: "What's the weather forecast for tomorrow?"
    ↓
Retrieval: No relevant wellness documents found
    ↓
Answer: "I don't have weather information..."
    ↓
Judge: IRRELEVANT - Context doesn't contain weather data
    ↓
Return: "I don't have enough information... Please rephrase"
```

## Implementation Details

### Node Functions

#### `_judge_response_node`
- Evaluates current answer against context
- Uses structured output for consistent verdicts
- Provides detailed feedback for refinement

#### `_route_after_judge`
- Routes based on verdict and iteration count
- Enforces max iteration limit (2)
- Finalizes response for terminal states

#### `_refine_query_node`
- Increments refinement counter
- Applies strategy based on iteration:
  - Iteration 0: Query rewriting
  - Iteration 1: Synonym expansion
- Clears previous feedback for fresh evaluation

#### `_compose_answer_node`
- Generates answer from retrieved context
- Incorporates judge feedback if available
- Prompts LLM to address specific issues

## Benefits

1. **Quality Assurance**: Automatic validation of answer quality
2. **Self-Correction**: Iterative refinement without user intervention
3. **Transparency**: Clear feedback on why refinement is needed
4. **Bounded Iteration**: Max 2 refinements prevents infinite loops
5. **Graceful Degradation**: Returns best available answer after max iterations

## Configuration

### Environment Variables

```bash
OPENAI_API_KEY=your-api-key
OPENAI_MODEL=gpt-4o-mini  # or gpt-4o for better judge performance
```

### Tunable Parameters

- **Max Iterations**: Currently 2 (line 206 in agent.py)
- **Retrieval Top-K**: 8 chunks (line 145 in agent.py)
- **Score Threshold**: 0.15 (line 148 in agent.py)
- **Temperature**: 0.1 for consistency (line 93 in agent.py)

## Testing

Run the test script:

```bash
python test_agentic_flow.py
```

This will demonstrate the complete agentic flow with a sample query.

## Future Enhancements

1. **Dynamic Strategy Selection**: Choose refinement strategy based on feedback type
2. **Multi-Query Retrieval**: Parallel retrieval with multiple query variations
3. **Confidence Scoring**: Numeric confidence alongside verdict
4. **User Feedback Loop**: Learn from user corrections
5. **Query Decomposition**: Break complex questions into sub-questions (already in prompts)

## Monitoring

The agentic flow can be monitored through:
- LangGraph state inspection
- Phoenix/OpenTelemetry tracing (already configured)
- Refinement count tracking
- Judge verdict distribution

## References

- LangGraph Documentation: https://langchain-ai.github.io/langgraph/
- LLM-as-Judge Pattern: https://arxiv.org/abs/2306.05685
- RAG Best Practices: https://www.anthropic.com/research/retrieval-augmented-generation