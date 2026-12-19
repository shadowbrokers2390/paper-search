# Paper search

Search about 20,000 recent machine-learning papers from arXiv by meaning. Ask "how do diffusion models generate images?" and it finds papers about that topic, even when they never use those exact words.

## How it works

1. **Fetch.** `fetch.py` downloads titles and abstracts of recent papers in machine learning, language, vision and AI from the arXiv API.
2. **Embed.** `build_index.py` runs each title and abstract through a small language model (`all-MiniLM-L6-v2`). The model turns text into a list of 384 numbers, called an embedding. Texts with similar meaning get similar numbers.
3. **Search.** Your question goes through the same model. `search.py` compares its embedding with every paper's embedding using cosine similarity (how closely two vectors point the same way) and returns the closest matches.
4. **Serve.** `app.py` is a FastAPI server with a search page and a JSON API.
5. **Similar papers.** To find papers like one you already have, the search uses that paper's stored embedding as the question and leaves the paper itself out of the results.

## Run it

Needs Python 3.10 or later. In PowerShell, from this folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python fetch.py
python build_index.py
uvicorn app:app
```

Then open http://localhost:8000.

What each step downloads or takes:

- `pip install`: about 1 GB of packages, mostly PyTorch.
- `fetch.py`: about 30 MB of paper data, around 5 minutes because arXiv asks for a pause between requests.
- `build_index.py`: the model, about 90 MB, on first run. Embedding 20,000 papers takes roughly 5–15 minutes on a laptop CPU.

Search from the terminal instead of the browser:

```powershell
python search.py "graph neural networks for traffic prediction"
```

Or call the API:

```
GET /api/search?q=protein+folding&k=5
```

## Find similar papers

Every result on the search page has a **Similar papers** button. It shows the papers whose embeddings sit closest to that paper's own embedding.

You can also paste a whole abstract into the search box, for example your own project idea, to check what has already been published on it.

From the API, give an arXiv ID or link:

```
GET /api/similar?id=2401.00001&k=5
GET /api/similar?id=https://arxiv.org/abs/2401.00001v2
```

It returns `{"paper": ..., "results": [...]}`, or a 404 if the paper isn't in the index.

## Options

```powershell
python fetch.py --categories cs.LG stat.ML --per-category 2000
```

After fetching again, rerun `build_index.py` so the vectors match the papers.

## Tests

```powershell
python tests/test_core.py
```

## Credits

Thank you to arXiv for use of its open access interoperability. Paper metadata comes from the [arXiv API](https://info.arxiv.org/help/api/index.html). Embeddings use [sentence-transformers](https://www.sbert.net/).
