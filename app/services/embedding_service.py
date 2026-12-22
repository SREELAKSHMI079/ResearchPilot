
import os
import time

from google import genai
from google.genai import types


MODEL_NAME = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768

_client = None


def get_client():
    global _client

    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")

        _client = genai.Client(api_key=api_key)

    return _client




def generate_embeddings(
    texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT"
) -> list[list[float]]:

    if not texts:
        raise ValueError("Input texts cannot be empty.")

    if any(not text.strip() for text in texts):
        raise ValueError("Texts cannot contain empty strings.")

    if task_type not in {"RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"}:
        raise ValueError("Invalid embedding task type.")

    client = get_client()
    all_embeddings = []

    batch_size = 50

    for start in range(0, len(texts), batch_size):
        if start > 0:
            print("Waiting 31 seconds to respect Gemini embedding quota...", flush=True)
            time.sleep(31)

        batch = texts[start:start + batch_size]

        response = client.models.embed_content(
            model=MODEL_NAME,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBEDDING_DIMENSIONS
            )
        )

        all_embeddings.extend(
            embedding.values for embedding in response.embeddings
        )

    return all_embeddings


