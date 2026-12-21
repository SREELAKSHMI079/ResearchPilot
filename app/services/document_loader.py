
from pathlib import Path
from pypdf import PdfReader


def load_pdf_with_metadata(file_path: str) -> list[dict]:
    """
    Extract PDF text while preserving page numbers.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    reader = PdfReader(str(path))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text and text.strip():
            pages.append({
                "page_number": page_number,
                "text": text.strip()
            })

    if not pages:
        raise ValueError("No readable text found in this PDF.")

    return pages


def load_pdf(file_path: str) -> str:
    """
    Backward-compatible PDF text loader.
    """

    pages = load_pdf_with_metadata(file_path)

    return "\n".join(
        f"--- Page {page['page_number']} ---\n{page['text']}"
        for page in pages
    )
