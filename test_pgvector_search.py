
from app.services.vector_store import VectorStore
from app.services.database import SessionLocal
from app.models.document_chunk import DocumentChunk
from sqlalchemy import delete
from app.services.database import Base, engine


def test_pgvector_semantic_search(monkeypatch):
    Base.metadata.create_all(bind=engine)
    # Use deterministic fake embeddings so CI doesn't need Gemini API access.
    def mock_embeddings(texts, task_type="RETRIEVAL_DOCUMENT"):
        embeddings = []

        for text in texts:
            vector = [0.0] * 768
            index = sum(ord(char) for char in text) % 768
            vector[index] = 1.0
            embeddings.append(vector)

        return embeddings

    monkeypatch.setattr(
        "app.services.vector_store.generate_embeddings",
        mock_embeddings
    )

    store = VectorStore()
    document_id = "pgvector_search_test"

    try:
        store.add_documents(
            chunks=[
                "Retrieval augmented generation combines information retrieval with language models.",
                "Vector databases store numerical embeddings for semantic similarity search.",
                "Photosynthesis is the process by which plants convert sunlight into chemical energy.",
                "Dense retrieval finds relevant documents using embedding similarity."
            ],
            document_id=document_id
        )

        results = store.search(
            query="How do vector embeddings help retrieve relevant information?",
            top_k=2,
            document_id=document_id
        )

        assert len(results["documents"][0]) == 2
        assert len(results["metadatas"][0]) == 2

    finally:
        with SessionLocal() as db:
            db.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_id == document_id
                )
            )
            db.commit()
