
from sqlalchemy import select

from app.services.vector_store import VectorStore
from app.services.database import SessionLocal
from app.models.document_chunk import DocumentChunk


def test_document_reingestion():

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

    # Verify stored chunks in PostgreSQL
    with SessionLocal() as db:

        results = db.execute(
            select(DocumentChunk).where(
                DocumentChunk.document_id == document_id
            )
        ).scalars().all()

    stored_content = [row.content for row in results]

    print("Chunks currently stored:", len(results))
    print("Stored content:", stored_content)

    assert len(results) == 2
    assert set(stored_content) == {
        "Updated chunk one",
        "Updated chunk two"
    }

    print("\nSUCCESS: Old chunks were removed!")
