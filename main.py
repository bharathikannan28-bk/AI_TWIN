
from fastapi import FastAPI, UploadFile, File, HTTPException
from sqlalchemy.orm import sessionmaker
from pydantic import BaseModel

from database.connection import engine
from database.models import Base, Resume, ResumeChunk

from services import (
    extract_layout_text,
    create_chunks,
    generate_embedding,
    search_similar_chunks,
    generate_answer
)

import os
import shutil
import hashlib
import re


# 1. CREATE FASTAPI APPLICATION:

app = FastAPI(
    title="AI TWIN",
    description="Resume Extractor and Embedding API",
    version="1.0.0"
)


# 2. CHATBOT REQUEST MODEL:

class AskRequest(BaseModel):

    question: str
    resume_id: int = 13
    top_k: int = 3


# 3. CREATE DATABASE TABLES:

Base.metadata.create_all(bind=engine)


# 4. DATABASE SESSION:

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)


# 5. UPLOAD DIRECTORY:

UPLOAD_DIR = "uploads"

os.makedirs(UPLOAD_DIR, exist_ok=True)


# 6. EXTRACT CANDIDATE DETAILS:

def extract_candidate_details(text):

    # EXTRACT EMAIL

    email_match = re.search(
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
        text
    )

    email = email_match.group(0) if email_match else None


    # EXTRACT INDIAN MOBILE NUMBER

    phone_match = re.search(
        r'(?<!\d)(?:\+91[\s-]?)?([6-9]\d{9})(?!\d)',
        text
    )

    phone = phone_match.group(1) if phone_match else None


    # EXTRACT CANDIDATE NAME FROM FIRST LEVEL-1 HEADING

    name_match = re.search(
        r'(?m)^\s*#\s+(.+?)\s*$',
        text
    )

    candidate_name = None

    if name_match:

        candidate_name = name_match.group(1)

        # Remove Markdown formatting

        candidate_name = re.sub(
            r'[*_`]',
            '',
            candidate_name
        ).strip()

        if not candidate_name:
            candidate_name = None


    return {
        "candidate_name": candidate_name,
        "email": email,
        "phone": phone
    }



# 7. HOME API:

@app.get("/")
def home():

    return {
        "message": "Welcome to AI Twin",
        "status": "API is running"
    }


# 8. UPLOAD RESUME API:

@app.post("/upload-resume")
async def upload_resume(file: UploadFile = File(...)):

    print("\n========== NEW RESUME UPLOAD ==========")

    db = SessionLocal()

    file_path = None

    try:

        # STEP 1: VALIDATE FILE

        if not file.filename or not file.filename.lower().endswith(".pdf"):

            raise HTTPException(
                status_code=400,
                detail="Only PDF files are allowed"
            )

        filename = os.path.basename(file.filename)

        if not filename:
            raise HTTPException(
                status_code=400,
                detail="Invalid filename"
            )

        # STEP 2: SAVE PDF

        file_path = os.path.join(UPLOAD_DIR, filename)

        with open(file_path, "wb") as buffer:

            shutil.copyfileobj(file.file, buffer)

        print("STEP 1: PDF saved successfully")

        # STEP 3: CALCULATE SHA-256 HASH

        with open(file_path, "rb") as pdf_file:

            file_hash = hashlib.sha256(
                pdf_file.read()
            ).hexdigest()

        print("STEP 2: SHA-256 hash calculated")

        # STEP 4: CHECK DUPLICATE

        existing_resume = db.query(Resume).filter(
            Resume.file_hash == file_hash
        ).first()

        if existing_resume:

            raise HTTPException(
                status_code=409,
                detail=f"Resume already exists with ID: {existing_resume.id}"
            )

        print("STEP 3: No duplicate found")

        # STEP 5: EXTRACT RESUME TEXT

        extracted_text = extract_layout_text(file_path)

        if not extracted_text.strip():

            raise ValueError(
                "No text could be extracted from the PDF"
            )

        print("STEP 4: Resume text extracted successfully")

        # STEP 6: EXTRACT CANDIDATE DETAILS

        candidate_details = extract_candidate_details(
            extracted_text
        )

        print("STEP 5: Candidate details extracted")

        print(
            "Candidate name:",
            candidate_details["candidate_name"]
        )

        print(
            "Email:",
            candidate_details["email"]
        )

        print(
            "Phone:",
            candidate_details["phone"]
        )

        # STEP 7: CREATE CHUNKS

        chunks = create_chunks(
            extracted_text,
            chunk_size=2000,
            overlap=150
        )

        if not chunks:

            raise ValueError(
                "No resume chunks were created"
            )

        print(
            f"STEP 6: Total chunks created: {len(chunks)}"
        )

        # STEP 8: CREATE RESUME DATABASE RECORD

        new_resume = Resume(
            filename=filename,
            file_hash=file_hash,
            candidate_name=candidate_details["candidate_name"],
            email=candidate_details["email"],
            phone=candidate_details["phone"],
            extracted_text=extracted_text
        )

        db.add(new_resume)

        db.flush()

        print(
            f"STEP 7: Resume record created. ID: {new_resume.id}"
        )

        # STEP 9: GENERATE EMBEDDINGS

        chunk_records = []

        for index, chunk in enumerate(chunks, start=1):

            print(
                f"Generating embedding for chunk {index}..."
            )

            embedding = generate_embedding(
                chunk["content"]
            )

            if len(embedding) != 384:

                raise ValueError(
                    "Embedding dimension is not 384"
                )

            new_chunk = ResumeChunk(
                resume_id=new_resume.id,
                heading=chunk["heading"],
                chunk_number=chunk["chunk_number"],
                content=chunk["content"],
                word_count=chunk["word_count"],
                embedding=embedding
            )

            chunk_records.append(new_chunk)

        db.add_all(chunk_records)

        print("STEP 8: All chunk embeddings generated")

        # STEP 10: SAVE DATABASE RECORDS

        db.commit()

        db.refresh(new_resume)

        print("STEP 9: Database commit successful")

        # STEP 11: RETURN RESPONSE

        return {
            "message": "Resume, candidate details, chunks and embeddings stored successfully",
            "resume_id": new_resume.id,
            "filename": new_resume.filename,
            "candidate_name": new_resume.candidate_name,
            "email": new_resume.email,
            "phone": new_resume.phone,
            "total_chunks": len(chunks),
            "embedding_dimensions": 384,
            "extracted_text_length": len(extracted_text)
        }

    except HTTPException:

        db.rollback()
        raise

    except Exception as e:

        db.rollback()

        print("UPLOAD ERROR:", str(e))

        raise HTTPException(
            status_code=500,
            detail=f"Resume processing failed: {str(e)}"
        )

    finally:

        db.close()
        await file.close()


# 9. ASK THE AI TWIN CHATBOT:

@app.post("/ask")
def ask_question(request: AskRequest):

    db = SessionLocal()

    try:

        retrieved_chunks = search_similar_chunks(
            db=db,
            question=request.question,
            resume_id=request.resume_id,
            top_k=request.top_k
        )

        answer = generate_answer(
            request.question,
            retrieved_chunks
        )

        return {
            "question": request.question,
            "resume_id": request.resume_id,
            "answer": answer,
            "sources": [
                {
                    "chunk_id": chunk["chunk_id"],
                    "heading": chunk["heading"],
                    "similarity_score": chunk["similarity_score"]
                }
                for chunk in retrieved_chunks
            ]
        }

    except Exception as e:

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Chatbot error: {str(e)}"
        )

    finally:

        db.close()


# 10. GET ALL RESUMES:

@app.get("/resumes")
def get_all_resumes():

    db = SessionLocal()

    try:

        resumes = db.query(Resume).all()

        return {
            "total_resumes": len(resumes),
            "resumes": [
                {
                    "resume_id": resume.id,
                    "filename": resume.filename,
                    "candidate_name": resume.candidate_name,
                    "email": resume.email,
                    "phone": resume.phone
                }
                for resume in resumes
            ]
        }

    finally:

        db.close()


# 11. GET RESUME BY ID:

@app.get("/resumes/{resume_id}")
def get_resume_by_id(resume_id: int):

    db = SessionLocal()

    try:

        resume = db.query(Resume).filter(
            Resume.id == resume_id
        ).first()

        if not resume:

            raise HTTPException(
                status_code=404,
                detail="Resume not found"
            )

        return {
            "resume_id": resume.id,
            "filename": resume.filename,
            "candidate_name": resume.candidate_name,
            "email": resume.email,
            "phone": resume.phone,
            "extracted_text": resume.extracted_text
        }

    finally:

        db.close()