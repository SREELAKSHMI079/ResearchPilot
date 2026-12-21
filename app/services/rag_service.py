
from pathlib import Path

from app.services.document_loader import load_pdf_with_metadata
from app.services.text_splitter import split_text
from app.services.vector_store import VectorStore



class RAGService:

    def __init__(self):
        self.vector_store = VectorStore()

    def ingest_pdf(self, file_path: str) -> dict:

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        document_id = path.stem
        pages = load_pdf_with_metadata(str(path))

        all_chunks = []
        all_metadata = []

        for page in pages:

            chunks = split_text(
                page["text"],
                chunk_size=1000,
                chunk_overlap=200
            )

            for chunk in chunks:
                all_chunks.append(chunk)

                all_metadata.append({
                    "source": path.name,
                    "page_number": page["page_number"]
                })

        stored_count = self.vector_store.add_documents(
            chunks=all_chunks,
            document_id=document_id,
            metadatas=all_metadata
        )

        return {
            "document_id": document_id,
            "total_pages": len(pages),
            "total_chunks": len(all_chunks),
            "stored_chunks": stored_count
        }

    def retrieve(self, question: str, top_k: int = 3) -> list[dict]:

        results = self.vector_store.search(
            query=question,
            top_k=top_k
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        retrieved_chunks = []

        for document, metadata in zip(documents, metadatas):
            retrieved_chunks.append({
                "text": document,
                "source": metadata.get("source", "Unknown"),
                "page_number": metadata.get("page_number", "Unknown")
            })

        return retrieved_chunks

    def answer_question(self, question: str, top_k: int = 3) -> str:
        from app.services.llm_client import ask_llm

        chunks = self.retrieve(question, top_k)

        if not chunks:
            return "No relevant information found in the documents."

        context_parts = []

        for chunk in chunks:
            context_parts.append(
                f"Source: {chunk['source']}\n"
                f"Page: {chunk['page_number']}\n"
                f"Content: {chunk['text']}"
            )

        context = "\n\n".join(context_parts)

        prompt = f"""
You are ResearchPilot, a document question-answering assistant.

Answer using ONLY the retrieved document context.

Rules:
1. Do not invent information.
2. Cite the source filename and page number for factual claims.
3. If the answer is not present, explicitly say so.
4. Give clear and concise answers.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

Provide your answer with source references:
"""

        return ask_llm(prompt, [])
