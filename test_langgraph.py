
from app.agents.graph import research_graph


def test_research_graph():

    initial_state = {
        "question": (
            "Using the uploaded RAG survey paper, explain "
            "the differences between Naive RAG, Advanced RAG "
            "and Modular RAG."
        ),
        "conversation_history": [],
        "tool_calls": [],
        "tool_results": [],
        "agent_rounds": 0,
        "final_answer": ""
    }

    print("\n========== LANGGRAPH TEST ==========")

    result = research_graph.invoke(initial_state)

    print("\n========== FINAL RESEARCH REPORT ==========")
    print(result["final_answer"])

    print("\n========== EXECUTION SUMMARY ==========")
    print("Agent rounds:", result["agent_rounds"])
    print("Tools used:", result["tool_calls"])
    print("Total tool results:", len(result["tool_results"]))

    assert result["final_answer"], "No final answer generated."

    print("\nLangGraph test completed successfully!")


if __name__ == "__main__":
    test_research_graph()
