"""Load the paper index and find papers by meaning. Run directly for a quick search from the terminal."""
import json
import sys
from pathlib import Path

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DATA = Path(__file__).parent / "data"


def load_papers(path=DATA / "papers.jsonl"):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def top_k(embeddings, query_vec, k):
    """Return (row, score) for the k rows most similar to query_vec, best first.

    All vectors are unit length, so the dot product is the cosine similarity.
    """
    scores = embeddings @ query_vec
    k = min(k, len(scores))
    if k <= 0:
        return []
    best = np.argpartition(-scores, k - 1)[:k]
    best = best[np.argsort(-scores[best])]
    return [(int(i), float(scores[i])) for i in best]


class Index:
    def __init__(self, data_dir=DATA):
        from sentence_transformers import SentenceTransformer  # slow import, kept out of the tests

        self.papers = load_papers(data_dir / "papers.jsonl")
        self.embeddings = np.load(data_dir / "embeddings.npy")
        if len(self.papers) != len(self.embeddings):
            raise RuntimeError("papers.jsonl and embeddings.npy are out of sync: run build_index.py again")
        self.model = SentenceTransformer(MODEL)

    def search(self, query, k=10):
        vec = self.model.encode([query], normalize_embeddings=True)[0]
        return [dict(self.papers[i], score=round(s, 4)) for i, s in top_k(self.embeddings, vec, k)]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('usage: python search.py "your question"')
    for r in Index().search(" ".join(sys.argv[1:]), k=5):
        print(f"{r['score']:.3f}  {r['title']}\n       https://arxiv.org/abs/{r['id']}\n")
