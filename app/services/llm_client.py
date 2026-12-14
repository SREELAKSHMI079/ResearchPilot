
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.tools import TOOL_REGISTRY, get_tool_declarations

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing from .env")

client = genai.Client(api_key=api_key)


def ask_llm(question: str, conversation_history: list) -> str:
    start_time = time.time()

    user_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=question)]
    )

    contents = conversation_history + [user_message]

    agent_state = {
        "question": question,
        "tool_calls": [],
        "tool_results": [],
        "steps_completed": 0,
        "agent_rounds": 0
    }

    max_tool_rounds = 5
    max_retries = 3

    for round_number in range(max_tool_rounds + 1):

        # Call Gemini with retry handling
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        tools=[
                            types.Tool(
                                function_declarations=get_tool_declarations()
                            )
                        ]
                    )
                )
                break

            except Exception as error:
                print(f"API attempt {attempt + 1} failed: {error}")

                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

        else:
            return "Unable to contact the AI service. Please try again."

        agent_state["agent_rounds"] += 1

        # Check whether Gemini wants to use tools
        function_calls = response.function_calls or []

        if not function_calls:

            final_answer = response.text or "No response generated."

            if response.candidates:
                contents.append(response.candidates[0].content)

            conversation_history.clear()
            conversation_history.extend(contents)

            print("\n--- Agent Execution Summary ---")
            print(f"Agent rounds: {agent_state['agent_rounds']}")
            print(f"Tools used: {agent_state['tool_calls']}")
            print(f"Steps completed: {agent_state['steps_completed']}")
            print(f"Execution time: {time.time() - start_time:.2f}s")

            return final_answer

        # Prevent unlimited tool execution
        if round_number == max_tool_rounds:
            return "Maximum tool execution limit reached."
        contents.append(response.candidates[0].content)
        tool_responses = []

        # Execute requested tools
        for function_call in function_calls:

            tool_name = function_call.name
            arguments = function_call.args or {}

            print(f"\nGemini requested tool: {tool_name}")
            print(f"Arguments: {arguments}")

            tool = TOOL_REGISTRY.get(tool_name)

            try:
                if tool is None:
                    raise ValueError(f"Unknown tool: {tool_name}")

                result = tool["function"](**arguments)
                tool_output = {"result": result}

                print(f"Tool result: {result}")

            except Exception as error:
                tool_output = {"error": str(error)}
                print(f"Tool execution failed: {error}")

            agent_state["tool_calls"].append(tool_name)
            agent_state["tool_results"].append(tool_output)
            agent_state["steps_completed"] += 1

            tool_responses.append(
                types.Part.from_function_response(
                    name=tool_name,
                    response=tool_output
                )
            )

        # Send all tool results back to Gemini
        contents.append(
            types.Content(
                role="user",
                parts=tool_responses
            )
        )

    return "Maximum tool execution limit reached."
