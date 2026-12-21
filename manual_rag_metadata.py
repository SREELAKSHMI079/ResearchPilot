
from app.services.rag_service import RAGService

rag = RAGService()

pdf_path = input("Enter PDF path: ")

result = rag.ingest_pdf(pdf_path)

print("\nIngestion result:")
print(result)

question = input("\nAsk a question: ")

chunks = rag.retrieve(question, top_k=3)

print("\nRetrieved sources:")

for chunk in chunks:
    print("\nSource:", chunk["source"])
    print("Page:", chunk["page_number"])
    print("Content:", chunk["text"][:200])
