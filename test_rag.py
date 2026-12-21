
from app.services.rag_service import RAGService


rag = RAGService()

pdf_path = input("Enter your PDF path: ")

# Ingest document
print("\nIngesting document...")

result = rag.ingest_pdf(pdf_path)

print("\nIngestion completed!")
print("Document ID:", result["document_id"])
print("Characters:", result["total_characters"])
print("Chunks created:", result["total_chunks"])
print("Chunks stored:", result["stored_chunks"])

# Retrieve relevant information
question = input("\nAsk a question about your PDF: ")

print("\nSearching document...")

chunks = rag.retrieve(question, top_k=3)

print("\nRelevant information:")

for index, chunk in enumerate(chunks, start=1):
    print(f"\n--- Result {index} ---")
    print(chunk)
