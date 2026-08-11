"""Test script for the agentic RAG flow with LLM-as-Judge."""

import asyncio
import os
from dotenv import load_dotenv
from agent import KnowledgeAgent

load_dotenv()


async def test_agent():
    """Test the agentic flow with a sample query."""
    
    # Check if OpenAI API key is set
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not set in environment")
        return
    
    print("🚀 Initializing Knowledge Agent...")
    agent = KnowledgeAgent()
    
    # Test query
    test_query = "What are the benefits of regular exercise for mental health?"
    context_id = "test-context-001"
    
    print(f"\n📝 Test Query: {test_query}")
    print(f"🔑 Context ID: {context_id}\n")
    
    print("=" * 80)
    print("Starting Agentic RAG Flow")
    print("=" * 80)
    
    try:
        async for response in agent.stream(test_query, context_id):
            is_complete = response.get("is_task_complete", False)
            requires_input = response.get("require_user_input", False)
            content = response.get("content", "")
            
            if not is_complete and not requires_input:
                print(f"\n⏳ Status: {content}")
            elif requires_input:
                print(f"\n⚠️  Input Required: {content}")
            else:
                print(f"\n✅ Final Answer:\n{content}")
        
        print("\n" + "=" * 80)
        print("Flow completed successfully!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n❌ Error during execution: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                   Agentic RAG Flow Test with LLM-as-Judge                    ║
╚══════════════════════════════════════════════════════════════════════════════╝

This test demonstrates:
1. Query planning and retrieval
2. Answer composition
3. LLM-as-Judge evaluation (PASS/REFINE/IRRELEVANT)
4. Iterative refinement (up to 2 iterations)
5. Query rewriting strategies

""")
    
    asyncio.run(test_agent())

# Made with Bob
