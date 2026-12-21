from sqlalchemy import Column, Integer, String, Text
from pgvector.sqlalchemy import Vector

from app.services.database import Base


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(String(255), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    source = Column(String(500), nullable=True)
    page_number = Column(Integer, nullable=True)
    embedding = Column(Vector(768), nullable=False)