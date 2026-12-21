
from typing import TypedDict, Any


class ResearchState(TypedDict):

    question: str

    conversation_history: list[Any]

    tool_calls: list[str]

    tool_results: list[dict]

    agent_rounds: int

    final_answer: str
