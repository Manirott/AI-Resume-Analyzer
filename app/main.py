from fastapi import FastAPI, UploadFile, File, Body
from fastapi.middleware.cors import CORSMiddleware

from app.parser import extract_text_from_pdf
from app.llm import analyze_resume, ats_score

import os

os.makedirs("uploads", exist_ok=True)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "AI Resume Analyzer Running"
    }


@app.post("/upload-resume")
async def upload_resume(file: UploadFile = File(...)):

    file_path = f"uploads/{file.filename}"

    with open(file_path, "wb") as f:
        f.write(await file.read())

    text = extract_text_from_pdf(file_path)

    analysis = analyze_resume(text)

    return {
        "filename": file.filename,
        "analysis": analysis
    }


@app.post("/ats-score")
def ats(data: dict = Body(...)):

    resume = data.get("resume", {})

    job = data.get("job_description", "")

    result = ats_score(resume, job)

    return {
        "ats_result": result
    }