
from app.services.database import Base, engine, SessionLocal
from app.models.conversation import ResearchSession, ResearchMessage
from app.models.document_chunk import DocumentChunk
from app.services.vector_store import VectorStore
from sqlalchemy import delete


def test_vector_store_insert_and_search(monkeypatch):

    Base.metadata.create_all(bind=engine)

    # Mock Gemini embeddings for CI
    def mock_embeddings(texts, task_type="RETRIEVAL_DOCUMENT"):
        embeddings = []

        for text in texts:
            vector = [0.0] * 768
            normalized_text = text.lower()

            if task_type == "RETRIEVAL_QUERY":
                index = 0 if any(
                    word in normalized_text
                    for word in ["ai", "medicine", "healthcare"]
                ) else 10
            elif "healthcare" in normalized_text:
                index = 0
            else:
                index = 1 + sum(ord(c) for c in normalized_text) % 766

            vector[index] = 1.0
            embeddings.append(vector)

        return embeddings

    monkeypatch.setattr(
        "app.services.vector_store.generate_embeddings",
        mock_embeddings
    )

    store = VectorStore()
    document_id = "test_document"

    chunks = [
        "Artificial Intelligence is transforming healthcare.",
        "Machine learning helps computers learn from data.",
        "Vector databases store numerical embeddings.",
        "Python is widely used for backend development."
    ]

    try:
        count = store.add_documents(
            chunks=chunks,
            document_id=document_id
        )

        assert count == 4

        results = store.search(
            query="How is AI used in medicine?",
            top_k=2,
            document_id=document_id
        )

        assert len(results["documents"][0]) == 2

        assert any(
            "healthcare" in document.lower()
            for document in results["documents"][0]
        )

    finally:
        with SessionLocal() as db:
            db.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_id == document_id
                )
            )
            db.commit()
