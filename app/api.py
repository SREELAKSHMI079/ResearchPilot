
import os
import uuid
import tempfile
from pathlib import Path
from app.services.database import Base, engine
from app.models.conversation import ResearchSession, ResearchMessage
from app.models.document_chunk import DocumentChunk
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from app.services.database import check_pgvector

from app.services.research_service import run_research
from app.services.conversation_service import (
    get_all_sessions,
    get_conversation_history,
    session_exists,
)
from app.services.database import test_connection
from app.services.rag_service import RAGService


app = FastAPI(
    title="ResearchPilot API",
    description="Agentic AI Research Assistant API",
    version="1.0.0",
)

@app.get("/debug/database")
def debug_database():
    result = check_pgvector()

    return {
        "database": result[0],
        "schema": result[1],
        "user": result[2],
        "search_path": result[3],
        "vector_type": result[4]
    }
Base.metadata.create_all(bind=engine)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ResearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    session_id: int | None = Field(default=None, gt=0)


class ResearchResponse(BaseModel):
    session_id: int
    answer: str

class DocumentQuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    top_k: int = Field(default=5, ge=1, le=10)

@app.get("/")
def root():
    return {
        "message": "Welcome to ResearchPilot API",
        "status": "running",
    }


@app.get("/health")
def health():
    try:
        database_status = test_connection()
        return {
            "api": "healthy",
            "database": "connected" if database_status else "disconnected",
        }
    except Exception:
        raise HTTPException(
            status_code=503,
            detail="Database connection failed",
        )


@app.post("/research", response_model=ResearchResponse)
def research(request: ResearchRequest):

    if (
        request.session_id is not None
        and not session_exists(request.session_id)
    ):
        raise HTTPException(
            status_code=404,
            detail="Research session not found.",
        )

    try:
        result = run_research(
            question=request.question,
            session_id=request.session_id,
        )

        return ResearchResponse(
            session_id=result["session_id"],
            answer=result["answer"],
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Research request failed.",
        )


@app.get("/sessions")
def sessions():
    return get_all_sessions()


@app.get("/sessions/{session_id}")
def session_history(session_id: int):
    history = get_conversation_history(session_id)

    if not history:
        raise HTTPException(
            status_code=404,
            detail="Session not found or contains no messages",
        )

    return {
        "session_id": session_id,
        "messages": history,
    }



@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):

    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    temp_path = None

    try:
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        if len(contents) > 20 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="File size must not exceed 20 MB."
            )

        if not contents.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="Invalid PDF file."
            )

        safe_filename = Path(file.filename).name

        # Generate a unique ID for every upload
        document_id = str(uuid.uuid4())

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:
            temp_file.write(contents)
            temp_path = temp_file.name

        rag_service = RAGService()

        result = rag_service.ingest_pdf(
            file_path=temp_path,
            document_id=document_id,
            source_filename=safe_filename
        )

        return {
            "message": "PDF uploaded and processed successfully.",
            **result
        }
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        print("PDF PROCESSING ERROR:", str(e), flush=True)
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {str(e)}"
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()



class DocumentQuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    document_id: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=10)

class DocumentAnalysisRequest(BaseModel):
    document_id: str = Field(min_length=1)

@app.post("/documents/ask")
def ask_document(request: DocumentQuestionRequest):

    try:
        rag_service = RAGService()

        answer = rag_service.answer_question(
            question=request.question,
            top_k=request.top_k,
            document_id=request.document_id
        )

        return {
            "document_id": request.document_id,
            "question": request.question,
            "answer": answer
        }

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


@app.post("/documents/analyze")
def analyze_document(request: DocumentAnalysisRequest):

    try:
        rag_service = RAGService()

        analysis = rag_service.analyze_document(
            document_id=request.document_id
        )

        return {
            "document_id": request.document_id,
            "analysis": analysis
        }

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail="Document analysis failed."
        )

