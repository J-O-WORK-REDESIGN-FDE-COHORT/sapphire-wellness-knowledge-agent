"""Debug script to trace the agentic flow execution."""

import os
from dotenv import load_dotenv
from agent import KnowledgeAgent, AgentState

load_dotenv()


def debug_agent():
    """Debug the agent flow step by step."""
    
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ OPENAI_API_KEY not set")
        return
    
    print("🔍 Initializing agent...")
    agent = KnowledgeAgent()
    
    # Create initial state
    inputs: AgentState = {
        "user_query": "Test query",
    }
    
    config = {"configurable": {"thread_id": "debug-001"}}
    
    print("\n📊 Streaming graph execution...")
    step_count = 0
    for step in agent.graph.stream(inputs, config, stream_mode="values"):  # type: ignore
        step_count += 1
        print(f"\n--- Step {step_count} ---")
        print(f"Keys in state: {list(step.keys())}")
        
        if "judgement" in step:
            print(f"Judgement: {step.get('judgement')}")
        if "feedback" in step:
            print(f"Feedback: {step.get('feedback')}")
        if "current_answer" in step:
            answer = step.get('current_answer', '')
            print(f"Current Answer: {answer[:100]}..." if len(answer) > 100 else f"Current Answer: {answer}")
        if "structured_response" in step:
            resp = step.get('structured_response')
            print(f"Structured Response: {resp}")
    
    print(f"\n✅ Total steps: {step_count}")
    
    # Get final state
    print("\n🎯 Getting final state...")
    final_state = agent.graph.get_state(config)  # type: ignore
    print(f"Final state keys: {list(final_state.values.keys())}")
    print(f"Structured response: {final_state.values.get('structured_response')}")


if __name__ == "__main__":
    debug_agent()

# Made with Bob
