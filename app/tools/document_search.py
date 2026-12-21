
from app.services.rag_service import RAGService
from app.tools.registry import register_tool

rag_service = RAGService()


def document_search(query: str, top_k: int = 3) -> dict:
    """Retrieve relevant information from uploaded PDF documents."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Document search query cannot be empty.")

    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise TypeError("top_k must be an integer.")

    top_k = max(1, min(top_k, 5))

    chunks = rag_service.retrieve(
        question=query.strip(),
        top_k=top_k
    )

    results = []

    for chunk in chunks:
        results.append({
            "content": chunk["text"],
            "source": chunk["source"],
            "page_number": chunk["page_number"]
        })

    return {
        "query": query,
        "total_results": len(results),
        "results": results
    }


register_tool(
    "document_search",
    document_search,
    "Search uploaded PDF documents for relevant information. Returns matching text with source filenames and page numbers.",
    {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Question or topic to search for in uploaded documents."
            },
            "top_k": {
                "type": "integer",
                "description": "Number of relevant document chunks to retrieve, maximum 5."
            }
        },
        "required": ["query"]
    }
)
