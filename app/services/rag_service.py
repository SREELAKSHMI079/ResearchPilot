
from pathlib import Path

from app.services.document_loader import load_pdf_with_metadata
from app.services.text_splitter import split_text
from app.services.vector_store import VectorStore


class RAGService:

    def __init__(self):
        self.vector_store = VectorStore()

    def ingest_pdf(
        self,
        file_path: str,
        document_id: str | None = None,
        source_filename: str | None = None
    ) -> dict:

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        document_id = document_id or path.stem
        source_filename = source_filename or path.name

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
                    "source": source_filename,
                    "page_number": page["page_number"]
                })

        stored_count = self.vector_store.add_documents(
            chunks=all_chunks,
            document_id=document_id,
            metadatas=all_metadata
        )

        return {
            "document_id": document_id,
            "filename": source_filename,
            "total_pages": len(pages),
            "total_chunks": len(all_chunks),
            "stored_chunks": stored_count
        }

    def retrieve(
        self,
        question: str,
        top_k: int = 3,
        document_id: str | None = None
    ) -> list[dict]:

        results = self.vector_store.search(
            query=question,
            top_k=top_k,
            document_id=document_id
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]

        retrieved_chunks = []

        for document, metadata in zip(documents, metadatas):
            retrieved_chunks.append({
                "text": document,
                "source": metadata.get("source", "Unknown"),
                "page_number": metadata.get("page_number", "Unknown"),
                "document_id": metadata.get("document_id")
            })

        return retrieved_chunks

    def answer_question(
        self,
        question: str,
        top_k: int = 3,
        document_id: str | None = None
    ) -> str:

        from app.services.llm_client import ask_llm

        chunks = self.retrieve(
            question=question,
            top_k=top_k,
            document_id=document_id
        )

        if not chunks:
            return "No relevant information found in the selected document."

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


    def analyze_document(self, document_id: str) -> str:

        from app.services.llm_client import ask_llm

        analysis_queries = [
            "What research problem does this paper address and what are its objectives?",
            "What are the main contributions and key findings of this paper?",
            "Explain the proposed methodology, models, architecture and techniques.",
            "What datasets, experimental setups and evaluation metrics are used?",
            "What are the experimental results and comparisons with existing methods?",
            "What limitations or challenges are discussed by the authors?",
            "What future research directions are suggested by the authors?",
        ]

        all_chunks = []
        seen_chunks = set()

        for query in analysis_queries:

            chunks = self.retrieve(
                question=query,
                top_k=3,
                document_id=document_id
            )

            for chunk in chunks:

                unique_key = (
                    chunk["page_number"],
                    chunk["text"]
                )

                if unique_key not in seen_chunks:
                    seen_chunks.add(unique_key)
                    all_chunks.append(chunk)

        if not all_chunks:
            return "No relevant content found in the selected document."

        context_parts = []

        for chunk in all_chunks:
            context_parts.append(
                f"Source: {chunk['source']}\n"
                f"Page: {chunk['page_number']}\n"
                f"Content: {chunk['text']}"
            )

        context = "\n\n".join(context_parts)

        prompt = f"""
You are ResearchPilot, an expert academic research paper analyst.

Analyze the research paper using ONLY the retrieved document passages below.

Prepare a structured research paper analysis with these sections:

1. Research Problem and Objectives
2. Abstract and Main Contributions
3. Methodology and Architecture
4. Datasets and Experimental Setup
5. Results and Findings
6. Limitations
7. Research Gaps
8. Future Research Directions

IMPORTANT RULES:

- Do not invent facts, datasets, metrics, results or methodologies.
- Cite the source filename and page number for factual claims.
- If information is unavailable in the retrieved passages, explicitly say so.
- Distinguish limitations explicitly acknowledged by the authors from
  research gaps inferred from the available evidence.
- Clearly label your own inferred research gaps.
- Do not present inferred future directions as author recommendations.
- Use clear academic language and detailed explanations.
- Do not claim to have reviewed sections that are not represented
  in the retrieved passages.

DOCUMENT CONTEXT:

{context}

Generate the structured analysis:
"""

        return ask_llm(prompt, [])
