"""Download paper titles and abstracts from the arXiv API into data/papers.jsonl.

arXiv asks API users to wait 3 seconds between requests, so a full run takes a few minutes.
"""
import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

API = "http://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}
PAGE_SIZE = 500
DATA = Path(__file__).parent / "data"


def parse(xml_text):
    """Turn one arXiv API response into a list of paper dicts."""
    papers = []
    for entry in ET.fromstring(xml_text).findall("a:entry", NS):
        url = entry.findtext("a:id", "", NS)
        if "/abs/" not in url:  # the API reports errors as entries without a paper link
            continue
        papers.append({
            "id": url.rsplit("/abs/", 1)[1],
            "title": " ".join(entry.findtext("a:title", "", NS).split()),
            "abstract": " ".join(entry.findtext("a:summary", "", NS).split()),
            "authors": [a.findtext("a:name", "", NS) for a in entry.findall("a:author", NS)],
            "published": entry.findtext("a:published", "", NS)[:10],
        })
    return papers


def fetch_page(category, start):
    query = urllib.parse.urlencode({
        "search_query": f"cat:{category}",
        "start": start,
        "max_results": PAGE_SIZE,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    })
    req = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": "paper-search/0.1"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError) as err:
            if attempt == 2:
                raise
            print(f"  request failed ({err}), retrying in 10 s")
            time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", nargs="+", default=["cs.LG", "cs.CL", "cs.CV", "cs.AI"])
    parser.add_argument("--per-category", type=int, default=5000)
    args = parser.parse_args()

    DATA.mkdir(exist_ok=True)
    papers = {}
    for cat in args.categories:
        for start in range(0, args.per_category, PAGE_SIZE):
            page = parse(fetch_page(cat, start))
            print(f"{cat} {start}-{start + len(page)}: {len(page)} papers")
            for p in page:
                papers.setdefault(p["id"], p)  # a paper can be listed in several categories
            time.sleep(3)
            if not page:
                break

    out = DATA / "papers.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for p in papers.values():
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"saved {len(papers)} unique papers to {out}")


if __name__ == "__main__":
    main()
