from dotenv import load_dotenv
load_dotenv()

from app.services.embedding_service import generate_embeddings

texts = [
    "Artificial Intelligence is transforming healthcare.",
    "Machine learning helps computers learn from data.",
    "Python is a popular programming language."
]

embeddings = generate_embeddings(texts)

print("Number of embeddings:", len(embeddings))
print("Vector dimensions:", len(embeddings[0]))
print("First embedding preview:", embeddings[0][:5])