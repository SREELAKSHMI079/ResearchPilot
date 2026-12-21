
import numpy as np

from sqlalchemy import select, delete
from pgvector.sqlalchemy import Vector

from app.services.database import SessionLocal
from app.models.document_chunk import DocumentChunk
from app.services.embedding_service import generate_embeddings


class VectorStore:

    def __init__(self, collection_name="researchpilot_documents"):
        pass

    def add_documents(
        self,
        chunks: list[str],
        document_id: str,
        metadatas: list[dict] | None = None
    ):

        if not chunks:
            raise ValueError("No chunks provided.")

        if metadatas is not None and len(metadatas) != len(chunks):
            raise ValueError("Metadata count must match chunks.")

        embeddings = generate_embeddings(
    chunks,
    task_type="RETRIEVAL_DOCUMENT"
)

        if metadatas is None:
            metadatas = [{} for _ in chunks]

        with SessionLocal() as db:

            db.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_id == document_id
                )
            )

            records = []

            for i, (chunk, embedding, metadata) in enumerate(
                zip(chunks, embeddings, metadatas)
            ):

                records.append(
                    DocumentChunk(
                        document_id=document_id,
                        chunk_index=i,
                        content=chunk,
                        source=metadata.get("source"),
                        page_number=metadata.get("page_number"),
                        embedding=embedding
                    )
                )

            db.add_all(records)
            db.commit()

        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int = 3,
        candidate_k: int = 15,
        diversity: float = 0.3,
        document_id: str | None = None
    ):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0 or candidate_k <= 0:
            raise ValueError("top_k and candidate_k must be positive.")

        if not 0 <= diversity <= 1:
            raise ValueError("Diversity must be between 0 and 1.")

        query_embedding = generate_embeddings(
    [query],
    task_type="RETRIEVAL_QUERY"
)[0]

        with SessionLocal() as db:

            statement = select(DocumentChunk)

            if document_id:
                statement = statement.where(
                    DocumentChunk.document_id == document_id
                )

            statement = (
                statement
                .order_by(
                    DocumentChunk.embedding.cosine_distance(
                        query_embedding
                    )
                )
                .limit(candidate_k)
            )

            rows = db.execute(statement).scalars().all()

        empty_result = {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

        if not rows:
            return empty_result

        documents = [row.content for row in rows]

        metadatas = [
            {
                "document_id": row.document_id,
                "chunk_index": row.chunk_index,
                "source": row.source or "Unknown",
                "page_number": row.page_number or "Unknown"
            }
            for row in rows
        ]

        embeddings = np.array([row.embedding for row in rows])
        query_vector = np.array(query_embedding)

        similarities = embeddings @ query_vector

        if len(rows) <= top_k:
            selected_indices = list(range(len(rows)))

        else:
            selected_indices = []
            remaining_indices = list(range(len(rows)))

            while remaining_indices and len(selected_indices) < top_k:

                best_index = None
                best_score = -float("inf")

                for index in remaining_indices:

                    relevance = similarities[index]

                    if not selected_indices:
                        redundancy = 0
                    else:
                        selected_embeddings = embeddings[selected_indices]

                        redundancy = np.max(
                            embeddings[index] @ selected_embeddings.T
                        )

                    score = (
                        (1 - diversity) * relevance
                        - diversity * redundancy
                    )

                    if score > best_score:
                        best_score = score
                        best_index = index

                selected_indices.append(best_index)
                remaining_indices.remove(best_index)

        distances = [
            1 - similarities[i]
            for i in selected_indices
        ]

        return {
            "documents": [[documents[i] for i in selected_indices]],
            "metadatas": [[metadatas[i] for i in selected_indices]],
            "distances": [distances]
        }
