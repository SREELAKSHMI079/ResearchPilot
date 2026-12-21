from app.services.document_loader import load_pdf

pdf_path = input("Enter the PDF file path: ")

try:
    text = load_pdf(pdf_path)

    print("\nPDF loaded successfully!")
    print("Extracted characters:", len(text))
    print("\nFirst 500 characters:\n")
    print(text[:500])

except Exception as error:
    print("Error:", error)