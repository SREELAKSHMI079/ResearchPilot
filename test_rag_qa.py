
from app.services.llm_client import ask_llm

conversation_history = []

question = """
You are researching Retrieval-Augmented Generation.

Use the document_search tool to investigate the uploaded research paper.

Answer these questions:

1. What is Retrieval-Augmented Generation (RAG)?
2. What are the main differences between Naive RAG, Advanced RAG and Modular RAG?
3. What are the major challenges in traditional RAG systems?
4. What improvements does Advanced RAG introduce?

Requirements:
- Retrieve relevant information from the uploaded PDF.
- Cite the exact source filename and page numbers.
- Do not invent information.
- Structure the answer with clear headings.
"""

answer = ask_llm(question, conversation_history)

print("\n========== RESEARCHPILOT REPORT ==========\n")
print(answer)
