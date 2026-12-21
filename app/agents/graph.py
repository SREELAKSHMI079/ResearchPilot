
import json

from langgraph.graph import StateGraph, START, END

from app.agents.state import ResearchState
from app.agents.nodes import agent_node, tool_node
from app.services.llm_client import (
    client,
    model_name,
    ask_groq
)
from google.genai import types


MAX_AGENT_ROUNDS = 3


def route_after_agent(state: ResearchState) -> str:

    if state["final_answer"]:
        return "end"

    if state["agent_rounds"] > MAX_AGENT_ROUNDS:
        return "synthesize"

    return "tools"


def final_synthesis_node(state: ResearchState) -> dict:
    """
    Generates the final report using all retrieved evidence.
    """

    print("[LangGraph] Generating final research report...")

    final_prompt = f"""
    Original question:
    {state["question"]}

    Retrieved evidence:
    {json.dumps(state["tool_results"], ensure_ascii=False, default=str)}

    Prepare a complete research report.

    Requirements:
    1. Answer every part of the original question.
    2. Use only information supported by retrieved evidence.
    3. Cite exact source filenames and page numbers.
    4. Never invent facts or citations.
    5. Mention when information is insufficient.
    6. Organize the answer with clear headings.
    """

    try:
        response = client.models.generate_content(
            model=model_name,
            contents=final_prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are ResearchPilot, an AI research assistant. "
                    "Generate accurate, source-cited research reports. "
                    "Do not use tools."
                )
            )
        )

        final_answer = response.text

        if not final_answer:
            raise ValueError("Gemini returned an empty response.")

    except Exception as error:
        print(f"[LangGraph] Gemini synthesis failed: {error}")
        print("[LangGraph] Activating Groq fallback.")

        final_answer = ask_groq(final_prompt, [])

    return {
        "final_answer": final_answer
    }


def build_research_graph():

    workflow = StateGraph(ResearchState)

    # Register nodes
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tool_node)
    workflow.add_node("synthesize", final_synthesis_node)

    # Starting point
    workflow.add_edge(START, "agent")

    # Conditional routing after agent
    workflow.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "tools": "tools",
            "synthesize": "synthesize",
            "end": END
        }
    )

    # Tool execution returns to agent
    workflow.add_edge("tools", "agent")

    # Final synthesis ends workflow
    workflow.add_edge("synthesize", END)

    return workflow.compile()


research_graph = build_research_graph()
