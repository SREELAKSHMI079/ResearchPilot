
from google.genai import types

from app.agents.graph import research_graph
from app.services.conversation_service import (
    create_session,
    save_message,
    get_conversation_history,
)


def run_research(question: str, session_id: int | None = None):
    # Create a session if this is a new conversation
    if session_id is None:
        session_id = create_session(question[:255])

    # Load previous conversation before saving the new question
    previous_messages = get_conversation_history(session_id)

    # Convert stored messages into Gemini conversation format
    conversation_history = []

    for message in previous_messages:
        role = "model" if message["role"] == "assistant" else "user"

        conversation_history.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=message["content"])]
            )
        )

    # Save the new user question
    save_message(session_id, "user", question)

    initial_state = {
        "question": question,
        "conversation_history": conversation_history,
        "tool_calls": [],
        "tool_results": [],
        "agent_rounds": 0,
        "final_answer": ""
    }

    # Execute LangGraph
    result = research_graph.invoke(initial_state)

    # Save the final answer
    answer = result["final_answer"]

    if answer:
        save_message(session_id, "assistant", answer)

    return {
        "session_id": session_id,
        "answer": answer
    }
