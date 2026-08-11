"""Test scenarios designed to trigger REFINE verdicts from the judge."""

# Questions that might trigger REFINE due to various issues:

REFINE_TEST_QUESTIONS = {
    "vague_query": {
        "question": "How does stress affect health?",
        "why_refine": "Too broad - could retrieve general stress info but miss specific mechanisms",
        "expected_refinement": "More specific query about stress impact on cardiovascular/immune/metabolic health"
    },
    
    "multi_aspect": {
        "question": "What's the relationship between sleep quality, blood glucose levels, and exercise performance?",
        "why_refine": "Complex multi-factor question - initial answer might miss connections between all three",
        "expected_refinement": "Break down into sub-questions or focus on specific relationships"
    },
    
    "ambiguous_terms": {
        "question": "How can I improve my wellness scores?",
        "why_refine": "Ambiguous term 'wellness scores' - might retrieve generic wellness info",
        "expected_refinement": "Clarify specific metrics: activity scores, sleep scores, HRV, etc."
    },
    
    "temporal_aspect": {
        "question": "What happens to blood pressure during and after intense exercise?",
        "why_refine": "Temporal complexity - might get info about one phase but miss the other",
        "expected_refinement": "Separate queries for acute vs. recovery phase blood pressure changes"
    },
    
    "causal_chain": {
        "question": "Why does poor sleep lead to weight gain?",
        "why_refine": "Requires causal chain explanation - might get partial mechanisms",
        "expected_refinement": "Focus on specific pathways: hormones, metabolism, appetite regulation"
    },
    
    "comparative": {
        "question": "Is morning or evening exercise better for blood glucose control?",
        "why_refine": "Comparative question - might retrieve info about one but not compare",
        "expected_refinement": "Retrieve specific studies on timing effects"
    },
    
    "population_specific": {
        "question": "How should diabetics adjust their exercise routine?",
        "why_refine": "Population-specific - might get general exercise info without diabetic considerations",
        "expected_refinement": "Focus on diabetes-specific exercise guidelines and precautions"
    },
    
    "mechanism_focused": {
        "question": "What's the mechanism behind exercise-induced improvements in insulin sensitivity?",
        "why_refine": "Requires detailed mechanistic explanation - might get surface-level info",
        "expected_refinement": "Query for molecular/cellular mechanisms of insulin sensitivity"
    },
    
    "threshold_question": {
        "question": "How much sleep is needed to maintain optimal cognitive function?",
        "why_refine": "Requires specific quantitative answer - might get qualitative info",
        "expected_refinement": "Focus on sleep duration studies and cognitive performance metrics"
    },
    
    "interaction_effect": {
        "question": "Does caffeine consumption affect the relationship between exercise and sleep quality?",
        "why_refine": "Complex interaction - might miss the moderating effect of caffeine",
        "expected_refinement": "Query for caffeine-exercise-sleep interaction studies"
    }
}


def print_test_scenarios():
    """Print all test scenarios with explanations."""
    print("=" * 80)
    print("REFINE VERDICT TEST SCENARIOS")
    print("=" * 80)
    
    for key, scenario in REFINE_TEST_QUESTIONS.items():
        print(f"\n📋 Scenario: {key.upper().replace('_', ' ')}")
        print(f"❓ Question: {scenario['question']}")
        print(f"🔍 Why REFINE: {scenario['why_refine']}")
        print(f"✨ Expected Refinement: {scenario['expected_refinement']}")
        print("-" * 80)


# RECOMMENDED TEST QUESTIONS (Most likely to trigger REFINE):

BEST_REFINE_CANDIDATES = [
    # 1. Multi-aspect question
    "What's the relationship between sleep quality, blood glucose levels, and exercise performance?",
    
    # 2. Vague but health-specific
    "How does stress affect my heart health?",
    
    # 3. Comparative with implicit context
    "Should I exercise before or after meals for better blood sugar control?",
    
    # 4. Mechanism-focused
    "Why does high-intensity exercise temporarily raise blood glucose in diabetics?",
    
    # 5. Population-specific with constraints
    "What's the safest way for someone with high blood pressure to start an exercise program?",
]


if __name__ == "__main__":
    print_test_scenarios()
    
    print("\n" + "=" * 80)
    print("🎯 TOP 5 QUESTIONS MOST LIKELY TO TRIGGER REFINE")
    print("=" * 80)
    
    for i, question in enumerate(BEST_REFINE_CANDIDATES, 1):
        print(f"\n{i}. {question}")
    
    print("\n" + "=" * 80)
    print("\n💡 TIP: Use these questions with test_agentic_flow.py")
    print("   They're designed to trigger the refinement loop!\n")

# Made with Bob
