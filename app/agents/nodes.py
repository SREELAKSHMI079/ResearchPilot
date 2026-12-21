
from app.services.llm_client import client, model_name
from app.tools import get_tool_declarations
from google.genai import types
from app.tools import TOOL_REGISTRY


def agent_node(state: dict) -> dict:
    """
    Sends the user's question and conversation context
    to Gemini and decides whether tools are required.
    """

    contents = state["conversation_history"].copy()

    # Add the original question only during the first round
    if state["agent_rounds"] == 0:
        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=state["question"]
                    )
                ]
            )
        )

    print(
        f"\n[LangGraph] Agent execution "
        f"round {state['agent_rounds'] + 1}"
    )

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            tools=[
                types.Tool(
                    function_declarations=get_tool_declarations()
                )
            ],
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL
            ),
            system_instruction="""
            You are ResearchPilot, an AI research assistant.

            1. Use document_search for uploaded document questions.
            2. Use web_search for current external information.
            3. Use calculator for calculations.
            4. Avoid unnecessary repeated tool calls.
            5. Base answers on retrieved evidence.
            6. Cite document filenames and page numbers.
            7. Never invent facts or citations.
            """
        )
    )

    # Save Gemini's response in conversation history
    if response.candidates:
        contents.append(response.candidates[0].content)

    final_answer = ""

    if not response.function_calls:
        final_answer = response.text or "No response generated."
        print("[LangGraph] Agent generated final answer.")

    else:
        print(
            f"[LangGraph] Agent requested "
            f"{len(response.function_calls)} tool(s)."
        )

    return {
        "conversation_history": contents,
        "tool_calls": state["tool_calls"] + [
            call.name for call in (response.function_calls or [])
        ],
        "agent_rounds": state["agent_rounds"] + 1,
        "final_answer": final_answer
    }





def tool_node(state: dict) -> dict:
    """
    Executes the tools requested by Gemini
    and sends their results back to the agent.
    """

    contents = state["conversation_history"]
    last_message = contents[-1]

    tool_responses = []
    tool_results = []

    for part in last_message.parts:

        function_call = getattr(part, "function_call", None)

        if not function_call:
            continue

        tool_name = function_call.name
        arguments = dict(function_call.args or {})

        print(f"\n[LangGraph] Executing tool: {tool_name}")
        print(f"[LangGraph] Arguments: {arguments}")

        tool = TOOL_REGISTRY.get(tool_name)

        try:
            if tool is None:
                raise ValueError(f"Unknown tool: {tool_name}")

            result = tool["function"](**arguments)

            tool_output = {"result": result}

            print("[LangGraph] Tool completed successfully.")

        except Exception as error:
            tool_output = {"error": str(error)}
            print(f"[LangGraph] Tool failed: {error}")

        tool_results.append(tool_output)

        tool_responses.append(
            types.Part.from_function_response(
                name=tool_name,
                response=tool_output
            )
        )

    # Send tool results back to Gemini
    contents.append(
        types.Content(
            role="user",
            parts=tool_responses
        )
    )

    return {
        "conversation_history": contents,
        "tool_results": state["tool_results"] + tool_results
    }



