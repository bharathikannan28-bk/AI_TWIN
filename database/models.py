from sqlalchemy import Column, Integer, String, Text, ForeignKey
from sqlalchemy.orm import declarative_base
from pgvector.sqlalchemy import Vector

Base = declarative_base()


# Main Resume Table
class Resume(Base):

    __tablename__ = "resumes"

    id = Column(Integer, primary_key=True, index=True)

    filename = Column(String(255))

    file_hash = Column(String(64), nullable=True)

    candidate_name = Column(String(100))

    email = Column(String(150))

    phone = Column(String(20))

    extracted_text = Column(Text)


# Resume Chunks Table
class ResumeChunk(Base):

    __tablename__ = "resume_chunks"

    id = Column(Integer, primary_key=True, index=True)

    resume_id = Column(
        Integer,
        ForeignKey("resumes.id"),
        nullable=False
    )

    heading = Column(String(255))

    chunk_number = Column(Integer)

    content = Column(Text)

    word_count = Column(Integer)

    embedding = Column(Vector(384), nullable=True)