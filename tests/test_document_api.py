
from fastapi.testclient import TestClient
from unittest.mock import patch

from app.api import app

client = TestClient(app)


def test_upload_rejects_non_pdf():
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "test.txt",
                b"This is not a PDF",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400


def test_upload_rejects_empty_file():
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "empty.pdf",
                b"",
                "application/pdf"
            )
        }
    )

    assert response.status_code == 400


@patch("app.api.RAGService")
def test_document_question(mock_rag_service):

    mock_rag_service.return_value.answer_question.return_value = (
        "RAG combines retrieval with generation. Source: paper.pdf, Page 2."
    )

    response = client.post(
        "/documents/ask",
        json={
            "question": "What is RAG?",
            "document_id": "test-document-123",
            "top_k": 5
        }
    )

    assert response.status_code == 200
    assert response.json()["document_id"] == "test-document-123"
    assert "RAG" in response.json()["answer"]


@patch("app.api.RAGService")
def test_document_analysis(mock_rag_service):

    mock_rag_service.return_value.analyze_document.return_value = (
        "Research problem: Improving retrieval quality."
    )

    response = client.post(
        "/documents/analyze",
        json={
            "document_id": "test-document-123"
        }
    )

    assert response.status_code == 200
    assert response.json()["document_id"] == "test-document-123"
    assert "Research problem" in response.json()["analysis"]
