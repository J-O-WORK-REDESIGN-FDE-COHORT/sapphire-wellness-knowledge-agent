"""Sapphire Wellness Knowledge Agent - Agentic RAG with LangGraph."""

from __future__ import annotations

import os
from collections.abc import AsyncIterable
from typing import Any, Literal, NotRequired, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from ingestion_service import PDFIngestionService
from prompts import (
    ANSWER_SYSTEM_PROMPT,
    JUDGE_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    QUERY_BREAKDOWN_PROMPT,
    QUERY_REWRITE_PROMPT,
    QUERY_SYNONYMS_PROMPT,
)

load_dotenv()

memory = MemorySaver()


class ResponseFormat(BaseModel):
    """Streaming/executor response payload."""

    status: Literal["input_required", "completed", "error"] = "completed"
    message: str


class RetrievalPlan(BaseModel):
    """Planner output for first-pass retrieval."""

    optimized_query: str = Field(description="Optimized semantic search query")
    topic: str | None = Field(default=None, description="Optional topic filter")
    tags: list[str] = Field(default_factory=list, description="Optional tag filters")


class JudgeVerdict(BaseModel):
    """Structured output schema for the LLM-as-Judge evaluation."""

    judgement: Literal["PASS", "REFINE", "IRRELEVANT"] = Field(
        description=(
            "PASS if the answer is accurate, grounded, and complete. "
            "REFINE if there are specific fixable issues (hallucinations, gaps, inaccuracies). "
            "IRRELEVANT if the context does not contain enough information to answer the question."
        )
    )
    feedback: str = Field(
        description=(
            "If judgement is REFINE: a numbered list of specific issues, "
            "where each issue states what is wrong, where the correct information "
            "is in the context, and what the fix should be. "
            "If judgement is PASS or IRRELEVANT: empty string."
        ),
        default="",
    )


class AgentState(TypedDict):
    """State for agentic retrieval and synthesis."""

    user_query: str
    plan: NotRequired[RetrievalPlan | None]
    final_results: NotRequired[list[dict[str, Any]]]
    current_answer: NotRequired[str | None]
    judgement: NotRequired[str | None]
    feedback: NotRequired[str | None]
    refinement_count: NotRequired[int]
    structured_response: NotRequired[ResponseFormat | None]


class KnowledgeAgent:
    """A2A-facing LangGraph RAG agent for wellness knowledge."""

    SUPPORTED_CONTENT_TYPES = ["text", "text/plain"]

    def __init__(self):
        openai_api_key = os.getenv("OPENAI_API_KEY")
        openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        if not openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for agent runtime.")

        self.model = ChatOpenAI(
            api_key=openai_api_key,  # type: ignore
            model=openai_model,
            temperature=0.1,
        )
        self.retriever = PDFIngestionService()
        self.graph = self._create_graph()

    def _create_graph(self) -> CompiledStateGraph:
        workflow = StateGraph(AgentState)
        workflow.add_node("plan_retrieval", self._plan_retrieval_node)
        workflow.add_node("retrieve_once", self._retrieve_once_node)
        workflow.add_node("compose_answer", self._compose_answer_node)
        workflow.add_node("judge_response", self._judge_response_node)
        workflow.add_node("refine_query", self._refine_query_node)
        workflow.add_node("finalize_response", self._finalize_response_node)

        workflow.set_entry_point("plan_retrieval")
        workflow.add_edge("plan_retrieval", "retrieve_once")
        workflow.add_edge("retrieve_once", "compose_answer")
        workflow.add_edge("compose_answer", "judge_response")
        
        # Conditional routing based on judge verdict
        workflow.add_conditional_edges(
            "judge_response",
            self._route_after_judge,
            {
                "pass": "finalize_response",
                "irrelevant": "finalize_response",
                "refine": "refine_query",
                "max_iterations": "finalize_response",
            },
        )
        workflow.add_edge("refine_query", "retrieve_once")
        workflow.add_edge("finalize_response", END)
        
        return workflow.compile(checkpointer=memory)

    def _plan_retrieval_node(self, state: AgentState) -> AgentState:
        planner = self.model.with_structured_output(RetrievalPlan)
        plan = planner.invoke(
            [
                SystemMessage(content=PLANNER_SYSTEM_PROMPT),
                HumanMessage(content=state["user_query"]),
            ]
        )
        state["plan"] = plan  # type: ignore
        return state

    def _retrieve_once_node(self, state: AgentState) -> AgentState:
        plan = state.get("plan") or RetrievalPlan(optimized_query=state["user_query"])
        results = self.retriever.semantic_search(
            query=plan.optimized_query or state["user_query"],
            top_k=8,
            topic=plan.topic,
            #tags=plan.tags,
            score_threshold=0.15,
        )
        state["final_results"] = list(results["matches"])
        return state

    def _compose_answer_node(self, state: AgentState) -> AgentState:
        contexts = state.get("final_results", [])
        if not contexts:
            state["current_answer"] = (
                "I could not find enough evidence in the knowledge base to answer this confidently. "
                "Please rephrase or narrow the question."
            )
            return state

        context_text = self._format_context(contexts)
        
        # If we have feedback from judge, include it in the prompt
        prompt_content = f"Question: {state['user_query']}\n\nContext:\n{context_text}"
        feedback = state.get("feedback")
        if feedback:
            prompt_content += f"\n\nPrevious answer had issues. Feedback:\n{feedback}\n\nPlease provide an improved answer addressing these issues."
        
        response = self.model.invoke(
            [
                SystemMessage(content=ANSWER_SYSTEM_PROMPT),
                HumanMessage(content=prompt_content),
            ]
        )
        state["current_answer"] = response.content if isinstance(response.content, str) else str(response.content)
        return state

    def _judge_response_node(self, state: AgentState) -> AgentState:
        """Judge the quality of the current answer."""
        current_answer = state.get("current_answer")
        if not current_answer:
            state["judgement"] = "IRRELEVANT"
            state["feedback"] = ""
            return state

        contexts = state.get("final_results", [])
        context_text = self._format_context(contexts)
        
        judge_prompt = JUDGE_PROMPT.format(
            question=state["user_query"],
            context=context_text,
            answer=current_answer,
        )
        
        judge = self.model.with_structured_output(JudgeVerdict)
        verdict = judge.invoke([HumanMessage(content=judge_prompt)])
        
        state["judgement"] = verdict.judgement  # type: ignore
        state["feedback"] = verdict.feedback  # type: ignore
        
        return state

    def _route_after_judge(self, state: AgentState) -> str:
        """Route based on judge verdict and iteration count."""
        judgement = state.get("judgement", "PASS")
        refinement_count = state.get("refinement_count", 0)
        
        # Check max iterations
        if refinement_count >= 2:
            return "max_iterations"
        
        if judgement == "PASS":
            return "pass"
        elif judgement == "IRRELEVANT":
            return "irrelevant"
        else:  # REFINE
            return "refine"

    def _finalize_response_node(self, state: AgentState) -> AgentState:
        """Finalize the response based on the routing decision."""
        judgement = state.get("judgement", "PASS")
        refinement_count = state.get("refinement_count", 0)
        
        # Check max iterations
        if refinement_count >= 2:
            current_answer = state.get("current_answer") or "Unable to generate a satisfactory answer."
            state["structured_response"] = ResponseFormat(
                status="completed",
                message=current_answer,
            )
            return state
        
        if judgement == "PASS":
            current_answer = state.get("current_answer") or ""
            state["structured_response"] = ResponseFormat(
                status="completed",
                message=current_answer,
            )
            return state
        elif judgement == "IRRELEVANT":
            state["structured_response"] = ResponseFormat(
                status="completed",
                message=(
                    "I don't have enough information in the knowledge base to answer this question. "
                    "Please try rephrasing your question or asking about a different topic."
                ),
            )
            return state
        
        return state

    def _refine_query_node(self, state: AgentState) -> AgentState:
        """Refine the query using different strategies based on iteration count and feedback."""
        refinement_count = state.get("refinement_count", 0)
        state["refinement_count"] = refinement_count + 1
        
        feedback = state.get("feedback") or ""
        user_query = state["user_query"]
        
        # Detect if query is complex and should be broken down
        is_complex = self._is_complex_query(user_query, feedback)
        
        # Choose strategy based on iteration and complexity
        if refinement_count == 0:
            if is_complex:
                # First refinement for complex query: break down into sub-questions
                strategy_prompt = QUERY_BREAKDOWN_PROMPT.format(question=user_query)
                print(f"🔍 Strategy: Query breakdown (complex question detected)")
            else:
                # First refinement for simple query: rewrite for clarity
                strategy_prompt = QUERY_REWRITE_PROMPT.format(question=user_query)
                print(f"🔍 Strategy: Query rewriting")
        else:
            # Second refinement: try synonyms
            strategy_prompt = QUERY_SYNONYMS_PROMPT.format(question=user_query)
            print(f"🔍 Strategy: Synonym expansion")
        
        response = self.model.invoke([HumanMessage(content=strategy_prompt)])
        refined_query = response.content if isinstance(response.content, str) else str(response.content)
        
        print(f"📝 Refined query: {refined_query[:200]}...")
        
        # Update plan with refined query
        planner = self.model.with_structured_output(RetrievalPlan)
        plan = planner.invoke(
            [
                SystemMessage(content=PLANNER_SYSTEM_PROMPT),
                HumanMessage(content=refined_query),
            ]
        )
        state["plan"] = plan  # type: ignore
        
        # Clear previous feedback for fresh evaluation
        state["feedback"] = ""
        
        return state

    def _is_complex_query(self, query: str, feedback: str) -> bool:
        """Detect if a query is complex and should be broken down."""
        # Complexity indicators in the query
        complexity_keywords = [
            "relationship between",
            "how does",
            "what's the connection",
            "compare",
            "difference between",
            "both",
            "and",
            "as well as",
            "multiple",
            "various",
            "several",
        ]
        
        # Complexity indicators in judge feedback
        feedback_indicators = [
            "multiple aspects",
            "several factors",
            "complex",
            "break down",
            "partially answers",
            "leaves key aspects",
            "missing important",
            "incomplete",
        ]
        
        query_lower = query.lower()
        feedback_lower = feedback.lower()
        
        # Check for multiple questions or conjunctions
        has_multiple_questions = query.count("?") > 1 or " and " in query_lower
        
        # Check for complexity keywords
        has_complexity_keywords = any(keyword in query_lower for keyword in complexity_keywords)
        
        # Check feedback for complexity indicators
        feedback_suggests_breakdown = any(indicator in feedback_lower for indicator in feedback_indicators)
        
        # Query is complex if it has multiple aspects or feedback suggests it
        return has_multiple_questions or has_complexity_keywords or feedback_suggests_breakdown

    @staticmethod
    def _format_context(matches: list[dict[str, Any]]) -> str:
        lines: list[str] = []
        for idx, item in enumerate(matches, start=1):
            meta = item.get("metadata", {})
            source = meta.get("source_file", "unknown")
            page = meta.get("page")
            citation = f"{source} p.{page}" if page else source
            lines.append(
                f"[{idx}] ({citation}) score={item.get('score', 0):.3f}\n{item.get('text', '')}"
            )
        return "\n\n".join(lines)

    async def stream(self, query: str, context_id: str) -> AsyncIterable[dict[str, Any]]:
        inputs: AgentState = {
            "user_query": query,
            "plan": None,
            "final_results": [],
            "structured_response": None,
        }
        config = {"configurable": {"thread_id": context_id}}

        yield {
            "is_task_complete": False,
            "require_user_input": False,
            "content": "Searching and composing a grounded response...",
        }

        for _ in self.graph.stream(inputs, config, stream_mode="values"):  # type: ignore
            pass

        final_response = self.get_agent_response(config)
        yield final_response

    def get_agent_response(self, config: dict[str, Any]) -> dict[str, Any]:
        current_state = self.graph.get_state(config)  # type: ignore
        structured_response = current_state.values.get("structured_response")
        if structured_response and isinstance(structured_response, ResponseFormat):
            return {
                "is_task_complete": structured_response.status == "completed",
                "require_user_input": structured_response.status != "completed",
                "content": structured_response.message,
            }
        return {
            "is_task_complete": False,
            "require_user_input": True,
            "content": "Unable to complete the request at the moment. Please try again.",
        }
