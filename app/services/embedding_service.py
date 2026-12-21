
from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Convert text into numerical embeddings.
    """

    if not texts:
        raise ValueError("Input texts cannot be empty.")

    if any(not text.strip() for text in texts):
        raise ValueError("Texts cannot contain empty strings.")

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return embeddings.tolist()
