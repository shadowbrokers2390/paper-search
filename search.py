"""Load the paper index and find papers by meaning. Run directly for a quick search from the terminal."""
import json
import re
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


def similar_rows(embeddings, row, k):
    """top_k using one paper's own vector, with that paper left out."""
    return [(i, s) for i, s in top_k(embeddings, embeddings[row], k + 1) if i != row][:k]


def normalize_id(text):
    """Accept '2401.00001', '2401.00001v2' or an arxiv.org abs/pdf link; return '2401.00001'."""
    text = re.sub(r"^.*arxiv\.org/(abs|pdf)/", "", text.strip())
    text = re.sub(r"\.pdf$", "", text)
    return re.sub(r"v\d+$", "", text)


class Index:
    def __init__(self, data_dir=DATA):
        from sentence_transformers import SentenceTransformer  # slow import, kept out of the tests

        self.papers = load_papers(data_dir / "papers.jsonl")
        self.embeddings = np.load(data_dir / "embeddings.npy")
        if len(self.papers) != len(self.embeddings):
            raise RuntimeError("papers.jsonl and embeddings.npy are out of sync: run build_index.py again")
        self.row_by_id = {normalize_id(p["id"]): i for i, p in enumerate(self.papers)}
        self.model = SentenceTransformer(MODEL)

    def _results(self, ranked):
        return [dict(self.papers[i], score=round(s, 4)) for i, s in ranked]

    def search(self, query, k=10):
        vec = self.model.encode([query], normalize_embeddings=True)[0]
        return self._results(top_k(self.embeddings, vec, k))

    def similar(self, paper_id, k=10):
        """Return (paper, papers most like it), or None if the paper isn't in the index."""
        row = self.row_by_id.get(normalize_id(paper_id))
        if row is None:
            return None
        return self.papers[row], self._results(similar_rows(self.embeddings, row, k))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('usage: python search.py "your question"')
    for r in Index().search(" ".join(sys.argv[1:]), k=5):
        print(f"{r['score']:.3f}  {r['title']}\n       https://arxiv.org/abs/{r['id']}\n")
