
import os
import time
from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

start = time.perf_counter()

response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {"role": "user", "content": "Reply with only the word OK"}
    ],
    max_tokens=256,
    reasoning_effort="low",
    reasoning_format="hidden"
)

print("Response:", repr(response.choices[0].message.content))
print("Finish reason:", response.choices[0].finish_reason)
print("Latency:", round(time.perf_counter() - start, 2), "seconds")
