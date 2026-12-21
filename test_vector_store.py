
from app.services.vector_store import VectorStore

store = VectorStore()

chunks = [
    "Artificial Intelligence is transforming healthcare.",
    "Machine learning helps computers learn from data.",
    "Vector databases store numerical embeddings.",
    "Python is widely used for backend development."
]

count = store.add_documents(
    chunks=chunks,
    document_id="test_document"
)

print("Documents stored:", count)

results = store.search(
    query="How is AI used in medicine?",
    top_k=2
)

print("\nSearch results:")

for document in results["documents"][0]:
    print("-", document)
