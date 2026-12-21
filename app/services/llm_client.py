
import os
import time
import json

from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq

from app.tools import TOOL_REGISTRY, get_tool_declarations

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

if not api_key:
    raise ValueError("GEMINI_API_KEY is missing from .env")

client = genai.Client(api_key=api_key,
                       http_options=types.HttpOptions(timeout=30000,
                    retry_options=types.HttpRetryOptions(
            attempts=1)))

groq_api_key = os.getenv("GROQ_API_KEY")
groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

groq_client = Groq(api_key=groq_api_key) if groq_api_key else None

def ask_groq(question: str, conversation_history: list) -> str:

    if groq_client is None:
        return "Gemini is unavailable and GROQ_API_KEY is missing."

    print("\n[Fallback] Switching to Groq...")

    system_prompt = """
    You are ResearchPilot, an AI research assistant.

    Research instructions:
    1. Use web_search for questions requiring current or external information.
    2. Base factual claims only on retrieved search results.
    3. Cite ONLY URLs returned by web_search.
    4. Never invent URLs or sources.
    5. Distinguish established findings from predictions.
    6. If reliable sources are insufficient, say so.
    7. Include source titles and clickable Markdown links.
    """

    messages = [{"role": "system", "content": system_prompt}]

    # Convert existing Gemini conversation history
    for item in conversation_history:
        role = getattr(item, "role", "user")
        message_role = "assistant" if role == "model" else "user"

        text_parts = []

        for part in getattr(item, "parts", []) or []:
            if getattr(part, "text", None):
                text_parts.append(part.text)

            function_call = getattr(part, "function_call", None)
            if function_call:
                text_parts.append(
                    f"Previous tool call: {function_call.name}"
                )

            function_response = getattr(part, "function_response", None)
            if function_response:
                text_parts.append(
                    f"Previous tool result: "
                    f"{function_response.name}: "
                    f"{function_response.response}"
                )

        if text_parts:
            messages.append({
                "role": message_role,
                "content": "\n".join(text_parts)
            })

    messages.append({"role": "user", "content": question})

    # Convert Google tool declarations to Groq/OpenAI format
    groq_tools = []

    for name, tool in TOOL_REGISTRY.items():
        declaration = tool["declaration"]

        schema = getattr(
            declaration,
            "parameters_json_schema",
            None
        )

        if hasattr(schema, "model_dump"):
            schema = schema.model_dump(exclude_none=True)

        groq_tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": declaration.description or name,
                "parameters": schema or {
                    "type": "object",
                    "properties": {}
                }
            }
        })

    max_tool_rounds = 3

    for round_number in range(max_tool_rounds + 1):

        try:
            start = time.perf_counter()

            response = groq_client.chat.completions.create(
                model=groq_model,
                messages=messages,
                tools=groq_tools,
                tool_choice="auto",
                max_tokens=2048,
                reasoning_effort="low",
                reasoning_format="hidden"
            )

            print(
                f"[Performance] Groq round "
                f"{round_number + 1}: "
                f"{time.perf_counter() - start:.2f}s"
            )

            assistant_message = response.choices[0].message
            tool_calls = assistant_message.tool_calls or []

            if not tool_calls:
                final_answer = (
                    assistant_message.content or "No response generated."
                )

                conversation_history.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=question)]
                    )
                )

                conversation_history.append(
                    types.Content(
                        role="model",
                        parts=[types.Part.from_text(text=final_answer)]
                    )
                )

                print("[Fallback] Groq completed successfully.")
                return final_answer

            if round_number == max_tool_rounds:
                return "Maximum tool execution limit reached."

            assistant_payload = {
                "role": "assistant",
                "content": assistant_message.content or "",
                "tool_calls": [
                    call.model_dump(exclude_none=True)
                    for call in tool_calls
                ]
            }

            messages.append(assistant_payload)

            for tool_call in tool_calls:

                tool_name = tool_call.function.name
                arguments = json.loads(
                    tool_call.function.arguments or "{}"
                )

                print(f"[Groq] Requested tool: {tool_name}")

                tool = TOOL_REGISTRY.get(tool_name)

                try:
                    if tool is None:
                        raise ValueError(f"Unknown tool: {tool_name}")

                    result = tool["function"](**arguments)
                    tool_output = {"result": result}

                except Exception as error:
                    tool_output = {"error": str(error)}

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(tool_output, default=str)
                })

        except Exception as error:
            print(f"[Groq] Fallback failed: {error}")
            return "Both Gemini and Groq are currently unavailable."

    return "Maximum tool execution limit reached."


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

    max_tool_rounds = 3
    max_retries = 2

    for round_number in range(max_tool_rounds + 1):

        # Send request to Gemini with retry handling
        for attempt in range(max_retries):
            try:
                request_start = time.perf_counter()

                print(
                    f"\n[Agent] Sending request to Gemini "
                    f"(round {round_number + 1})..."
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

                        Research instructions:
                        1. For questions about uploaded documents, use document_search.
                        2. Combine related questions into one broad document_search query
                           whenever possible.
                        3. Avoid repeating searches that retrieve similar information.
                        4. For current or external information, use web_search.
                        5. Base factual claims only on retrieved evidence.
                        6. Never invent facts, URLs, or citations.
                        7. For document answers, cite exact filenames and page numbers.
                        8. After retrieving sufficient evidence, stop searching
                           and synthesize the final answer.
                        """

                    )
                )

                print(
                    f"[Performance] Gemini round "
                    f"{round_number + 1}: "
                    f"{time.perf_counter() - request_start:.2f}s"
                )

                break

            except Exception as error:
                print(f"API attempt {attempt + 1} failed: {error}")

                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

        else:
            print("[Agent] Gemini unavailable. Activating Groq fallback.")
            return ask_groq(question, conversation_history)

        print("[Agent] Gemini response received.")
        agent_state["agent_rounds"] += 1

        # Check whether Gemini requested tools
        function_calls = response.function_calls or []

        # If Gemini has finished, return its answer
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

        # If tool limit is reached, synthesize using retrieved evidence
        if round_number == max_tool_rounds:

            print(
                "[Agent] Tool limit reached. "
                "Generating final research report..."
            )

            final_prompt = f"""
            Original question:
            {question}

            Retrieved evidence:
            {json.dumps(agent_state["tool_results"], ensure_ascii=False, default=str)}

            Do not call any more tools.

            Prepare a complete research report using the retrieved evidence.

            Requirements:
            1. Answer every part of the original question.
            2. Use only information supported by retrieved passages.
            3. Cite exact source filenames and page numbers.
            4. Do not invent facts or citations.
            5. Mention when information is insufficient.
            6. Organize the answer with clear headings.
            """

            final_answer = None

            # Retry Gemini final synthesis
            for attempt in range(max_retries):
                try:
                    final_response = client.models.generate_content(
                        model=model_name,
                        contents=final_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=(
                                "You are ResearchPilot, an AI research assistant. "
                                "Generate accurate, source-cited research reports. "
                                "Do not use external tools."
                            )
                        )
                    )

                    final_answer = final_response.text

                    if final_answer:
                        break

                except Exception as error:
                    print(
                        f"[Agent] Final synthesis attempt "
                        f"{attempt + 1} failed: {error}"
                    )

                    if attempt < max_retries - 1:
                        time.sleep(2 ** attempt)

            # Groq fallback if Gemini remains unavailable
            if not final_answer:
                print("[Agent] Activating Groq for final synthesis.")
                final_answer = ask_groq(final_prompt, [])

            contents.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=final_answer)]
                )
            )

            conversation_history.clear()
            conversation_history.extend(contents)

            print("[Agent] Final research report generated.")

            return final_answer

        # Save Gemini's tool-call message
        if response.candidates:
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

                print("[Agent] Executing tool:", tool_name)

                result = tool["function"](**arguments)

                print("[Agent] Tool execution completed.")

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

        # Send tool results back to Gemini
        contents.append(
            types.Content(
                role="user",
                parts=tool_responses
            )
        )

    return "Maximum tool execution limit reached."
