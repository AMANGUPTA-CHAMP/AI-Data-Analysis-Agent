"""
app.py
------
FastAPI backend for the Data Analysis Agent.

Endpoints:
  GET  /                      -> serves the UI
  POST /upload                -> upload a CSV, returns dataset_id + schema summary
  POST /ask                   -> ask a natural-language question about an uploaded dataset
  GET  /sample                -> loads the bundled sample sales dataset

Datasets are kept in an in-memory dict keyed by a UUID for the lifetime of
the server process (fine for a demo/portfolio deployment; a real product
would use a proper store).
"""

import os
import uuid

import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, HTMLResponse
from io import StringIO

from agent import run_agent

app = FastAPI(title="Data Analysis Agent")

DATASETS = {}  # dataset_id -> pd.DataFrame
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_PATH = os.path.join(BASE_DIR, "sample_data", "sales_data.csv")
INDEX_HTML_PATH = os.path.join(BASE_DIR, "templates", "index.html")


def _schema_summary(df: pd.DataFrame) -> dict:
    return {
        "columns": [
            {"name": c, "dtype": str(df[c].dtype), "sample": str(df[c].dropna().iloc[0]) if not df[c].dropna().empty else ""}
            for c in df.columns
        ],
        "row_count": len(df),
    }


@app.get("/", response_class=HTMLResponse)
async def index():
    with open(INDEX_HTML_PATH, "r", encoding="utf-8") as f:
        return f.read()


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    contents = await file.read()
    try:
        df = pd.read_csv(StringIO(contents.decode("utf-8", errors="ignore")))
    except Exception as e:
        return JSONResponse({"error": f"Could not parse CSV: {e}"}, status_code=400)

    dataset_id = uuid.uuid4().hex
    DATASETS[dataset_id] = df
    return {"dataset_id": dataset_id, "filename": file.filename, **_schema_summary(df)}


@app.get("/sample")
async def sample():
    df = pd.read_csv(SAMPLE_PATH)
    dataset_id = uuid.uuid4().hex
    DATASETS[dataset_id] = df
    return {"dataset_id": dataset_id, "filename": "sales_data.csv", **_schema_summary(df)}


@app.post("/ask")
async def ask(dataset_id: str = Form(...), question: str = Form(...)):
    df = DATASETS.get(dataset_id)
    if df is None:
        return JSONResponse({"error": "Dataset not found — please re-upload."}, status_code=404)

    steps, result = run_agent(df, question)
    return {"steps": steps, "result": result}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
