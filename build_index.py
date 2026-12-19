"""Embed every paper in data/papers.jsonl and save the vectors to data/embeddings.npy."""
import numpy as np
from sentence_transformers import SentenceTransformer

from search import DATA, MODEL, load_papers


def main():
    papers = load_papers()
    if not papers:
        raise SystemExit("no papers found: run fetch.py first")
    print(f"embedding {len(papers)} papers with {MODEL}")
    model = SentenceTransformer(MODEL)
    texts = [f"{p['title']}. {p['abstract']}" for p in papers]
    vectors = model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    np.save(DATA / "embeddings.npy", vectors.astype(np.float32))
    print(f"saved {vectors.shape} to {DATA / 'embeddings.npy'}")


if __name__ == "__main__":
    main()
