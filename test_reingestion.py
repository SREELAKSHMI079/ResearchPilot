
from sqlalchemy import select, delete

from app.services.vector_store import VectorStore
from app.services.database import SessionLocal
from app.models.document_chunk import DocumentChunk


def test_document_reingestion(monkeypatch):

    # Mock Gemini embeddings for CI
    def mock_embeddings(texts, task_type="RETRIEVAL_DOCUMENT"):
        return [[1.0] + [0.0] * 767 for _ in texts]

    monkeypatch.setattr(
        "app.services.vector_store.generate_embeddings",
        mock_embeddings
    )

    store = VectorStore()
    document_id = "reingestion_test"

    try:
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

        # Second upload: updated document with only 2 chunks
        store.add_documents(
            chunks=[
                "Updated chunk one",
                "Updated chunk two"
            ],
            document_id=document_id
        )

        # Verify stored chunks in PostgreSQL
        with SessionLocal() as db:
            results = db.execute(
                select(DocumentChunk).where(
                    DocumentChunk.document_id == document_id
                )
            ).scalars().all()

        stored_content = [row.content for row in results]

        assert len(results) == 2
        assert set(stored_content) == {
            "Updated chunk one",
            "Updated chunk two"
        }

    finally:
        with SessionLocal() as db:
            db.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_id == document_id
                )
            )
            db.commit()
