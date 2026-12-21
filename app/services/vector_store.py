
import chromadb
import numpy as np

from app.services.embedding_service import generate_embeddings


class VectorStore:

    def __init__(self, collection_name="researchpilot_documents"):

        self.client = chromadb.PersistentClient(path="./chroma_db")

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(
        self,
        chunks: list[str],
        document_id: str,
        metadatas: list[dict] | None = None
    ):

        if not chunks:
            raise ValueError("No chunks provided.")

        if metadatas is not None and len(metadatas) != len(chunks):
            raise ValueError("Metadata count must match chunk count.")

        embeddings = generate_embeddings(chunks)

        ids = [f"{document_id}_{i}" for i in range(len(chunks))]

        if metadatas is None:
            metadatas = [
                {"document_id": document_id, "chunk_index": i}
                for i in range(len(chunks))
            ]
        else:
            metadatas = [
                {
                    **metadata,
                    "document_id": document_id,
                    "chunk_index": i
                }
                for i, metadata in enumerate(metadatas)
            ]

        self.collection.delete(where={"document_id": document_id})

        self.collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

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

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive.")

        if not 0 <= diversity <= 1:
            raise ValueError("Diversity must be between 0 and 1.")

        where_filter = (
            {"document_id": document_id}
            if document_id else None
        )

        if where_filter:
            total_documents = self.collection.get(
            where=where_filter,
            include=[]
        )["ids"].__len__()
        else:
            total_documents = self.collection.count()

        empty_result = {
            "documents": [[]],
            "metadatas": [[]],
            "distances": [[]]
        }

        if total_documents == 0:
            return empty_result

        query_embedding = np.array(
            generate_embeddings([query])[0]
        )

        candidate_count = min(candidate_k, total_documents)

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=candidate_count,
            where=where_filter,
            include=["documents", "metadatas", "embeddings", "distances"]
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        embeddings = np.array(results["embeddings"][0])

        if not documents:
            return empty_result

        if len(documents) <= top_k:
            return {
                "documents": [documents],
                "metadatas": [metadatas],
                "distances": results["distances"]
            }

        query_norm = np.linalg.norm(query_embedding)
        candidate_norms = np.linalg.norm(embeddings, axis=1)

        query_similarities = (
            embeddings @ query_embedding
        ) / (candidate_norms * query_norm + 1e-10)

        selected_indices = []
        remaining_indices = list(range(len(documents)))

        while remaining_indices and len(selected_indices) < top_k:

            best_index = None
            best_score = -float("inf")

            for index in remaining_indices:

                relevance = query_similarities[index]

                if not selected_indices:
                    redundancy = 0
                else:
                    selected_embeddings = embeddings[selected_indices]

                    similarities = (
                        embeddings[index] @ selected_embeddings.T
                    ) / (
                        np.linalg.norm(embeddings[index])
                        * np.linalg.norm(selected_embeddings, axis=1)
                        + 1e-10
                    )

                    redundancy = np.max(similarities)

                score = (
                    (1 - diversity) * relevance
                    - diversity * redundancy
                )

                if score > best_score:
                    best_score = score
                    best_index = index

            selected_indices.append(best_index)
            remaining_indices.remove(best_index)

        return {
            "documents": [[documents[i] for i in selected_indices]],
            "metadatas": [[metadatas[i] for i in selected_indices]],
            "distances": [[results["distances"][0][i] for i in selected_indices]]
        }
