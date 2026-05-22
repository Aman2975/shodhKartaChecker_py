# main.py
import os
import sys
from fastapi import FastAPI, UploadFile, File, Form
import text_extraction
import preprocessing
# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine

# import pdfplumber
# import io

app = FastAPI()




@app.post("/detect")
async def detect(
    file:       UploadFile = File(...),
    job_name:   str        = Form(...),
    page_range: str        = Form("")
):
    # read raw bytes
    file_bytes = await file.read()

    # extract text from file
    text = text_extraction.extract_text(file_bytes, file.filename)
    preprocessed_text= preprocessing.preprocess(text)

    # print(text)

    # print(preprocessed_text['sentences'][])
    results=engine.detect(text)

    # print(results)



    if not text.strip():
        return { "error": "Could not extract text from file" }

    # run your existing core logic
    # result = await core(text)

    return {
        "local_matches":  results,
        # "web_matches":    result["web_matches"],
        # "ai_verdict":     result["ai_verdict"],
        # "max_similarity": result["max_similarity"],
        # "overall_risk":   result["overall_risk"],
        # "word_count":     len(text.split()),
        "extracted_text": text,  # full extracted text
        "word_count": len(text.split()),
        "char_count": len(text)
    }