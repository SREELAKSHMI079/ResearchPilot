
from sqlalchemy import select

from app.services.database import SessionLocal
from app.models.conversation import ResearchSession, ResearchMessage


def create_session(title: str) -> int:
    with SessionLocal() as db:
        session = ResearchSession(title=title)
        db.add(session)
        db.commit()
        db.refresh(session)
        return session.id


def save_message(session_id: int, role: str, content: str) -> int:
    if role not in ("user", "assistant"):
        raise ValueError("Role must be 'user' or 'assistant'.")

    with SessionLocal() as db:
        message = ResearchMessage(
            session_id=session_id,
            role=role,
            content=content
        )
        db.add(message)
        db.commit()
        db.refresh(message)
        return message.id


def get_conversation_history(session_id: int) -> list[dict]:
    with SessionLocal() as db:
        statement = (
            select(ResearchMessage)
            .where(ResearchMessage.session_id == session_id)
            .order_by(ResearchMessage.created_at, ResearchMessage.id)
        )

        messages = db.scalars(statement).all()

        return [
            {
                "role": message.role,
                "content": message.content
            }
            for message in messages
        ]


def get_all_sessions() -> list[dict]:
    with SessionLocal() as db:
        sessions = db.scalars(
            select(ResearchSession).order_by(
                ResearchSession.updated_at.desc()
            )
        ).all()

        return [
            {
                "id": session.id,
                "title": session.title,
                "created_at": session.created_at,
                "updated_at": session.updated_at
            }
            for session in sessions
        ]
def session_exists(session_id: int) -> bool:
    with SessionLocal() as db:
        return db.get(ResearchSession, session_id) is not None