
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import types

from app.services import llm_client


def test_agent_executes_tool_and_returns_answer():
    model_message = types.Content(
        role="model",
        parts=[types.Part.from_text(text="Calling calculator")]
    )

    tool_call = SimpleNamespace(
        name="multiply",
        args={"a": 12, "b": 5}
    )

    tool_response = SimpleNamespace(
        function_calls=[tool_call],
        candidates=[SimpleNamespace(content=model_message)],
        text=None
    )

    final_response = SimpleNamespace(
        function_calls=[],
        candidates=[],
        text="The answer is 60."
    )

    with patch.object(
        llm_client.client.models,
        "generate_content",
        side_effect=[tool_response, final_response]
    ):
        history = []
        answer = llm_client.ask_llm(
            "Multiply 12 by 5",
            history
        )

    assert "60" in answer
    assert len(history) > 0
