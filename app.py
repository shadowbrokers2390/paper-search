"""Web server: a search page at / and a JSON API at /api/search."""
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from search import Index

app = FastAPI(title="Paper search")
index = Index()  # loads the model and vectors once, at startup


# max_length allows a whole pasted abstract as the query
@app.get("/api/search")
def api_search(q: str = Query(..., min_length=1, max_length=2000), k: int = Query(10, ge=1, le=50)):
    return {"query": q, "results": index.search(q, k)}


@app.get("/api/similar")
def api_similar(paper_id: str = Query(..., alias="id", min_length=1, max_length=200), k: int = Query(10, ge=1, le=50)):
    found = index.similar(paper_id, k)
    if found is None:
        raise HTTPException(status_code=404, detail=f"paper {paper_id} is not in the index")
    paper, results = found
    return {"paper": paper, "results": results}


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
