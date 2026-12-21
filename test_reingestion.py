
from app.services.vector_store import VectorStore

store = VectorStore()

document_id = "reingestion_test"

# First upload: 4 chunks
store.add_documents(
    chunks=[
        "Chunk one",
        "Chunk two",
        "Chunk three",
        "Chunk four"
    ],
    document_id=document_id
)

print("First upload: 4 chunks")

# Second upload: updated document with only 2 chunks
store.add_documents(
    chunks=[
        "Updated chunk one",
        "Updated chunk two"
    ],
    document_id=document_id
)

print("Second upload: 2 chunks")

# Verify stored chunks
results = store.collection.get(
    where={"document_id": document_id}
)

print("Chunks currently stored:", len(results["ids"]))
print("Stored content:", results["documents"])

assert len(results["ids"]) == 2

print("\nSUCCESS: Old chunks were removed!")
