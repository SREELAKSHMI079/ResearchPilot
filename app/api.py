
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.services.research_service import run_research
from app.services.conversation_service import (
    get_all_sessions,
    get_conversation_history,
    session_exists,
)
from app.services.database import test_connection


app = FastAPI(
    title="ResearchPilot API",
    description="Agentic AI Research Assistant API",
    version="1.0.0",
)


class ResearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
    session_id: int | None = Field(default=None, gt=0)


class ResearchResponse(BaseModel):
    session_id: int
    answer: str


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
            detail="Research session not found."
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
            detail="Research request failed."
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
