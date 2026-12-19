"""Web server: a search page at / and a JSON API at /api/search."""
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse

from search import Index

app = FastAPI(title="Paper search")
index = Index()  # loads the model and vectors once, at startup


@app.get("/api/search")
def api_search(q: str = Query(..., min_length=1, max_length=300), k: int = Query(10, ge=1, le=50)):
    return {"query": q, "results": index.search(q, k)}


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
