"""Checks for the ranking and the arXiv parser. Needs only numpy: python tests/test_core.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fetch import parse  # noqa: E402
from search import normalize_id, similar_rows, top_k  # noqa: E402

SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v2</id>
    <published>2024-01-02T10:00:00Z</published>
    <title>A  Paper
      Title</title>
    <summary>  An abstract
      on two lines. </summary>
    <author><name>Ada Lovelace</name></author>
    <author><name>Alan Turing</name></author>
  </entry>
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format</id>
    <title>Error</title>
  </entry>
</feed>"""


def test_top_k():
    emb = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    q = np.array([0, 1], dtype=np.float32)
    assert [i for i, _ in top_k(emb, q, 2)] == [1, 2]
    assert [i for i, _ in top_k(emb, q, 10)] == [1, 2, 0]  # k larger than the index
    assert top_k(emb, q, 0) == []


def test_similar_rows():
    emb = np.array([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32)
    assert [i for i, _ in similar_rows(emb, 0, 2)] == [1, 2]  # the paper itself is left out
    assert [i for i, _ in similar_rows(emb, 0, 10)] == [1, 2]


def test_normalize_id():
    for raw in ["2401.00001", "2401.00001v2", " https://arxiv.org/abs/2401.00001v3 ", "arxiv.org/pdf/2401.00001v1.pdf"]:
        assert normalize_id(raw) == "2401.00001", raw


def test_parse():
    papers = parse(SAMPLE)
    assert len(papers) == 1  # the error entry is skipped
    p = papers[0]
    assert p["id"] == "2401.00001v2"
    assert p["title"] == "A Paper Title"
    assert p["abstract"] == "An abstract on two lines."
    assert p["authors"] == ["Ada Lovelace", "Alan Turing"]
    assert p["published"] == "2024-01-02"


if __name__ == "__main__":
    test_top_k()
    test_similar_rows()
    test_normalize_id()
    test_parse()
    print("all checks passed")
