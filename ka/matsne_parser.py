"""Matsne — Legislative Herald of Georgia (matsne.gov.ge) parser.

Enumeration: /ka/document/search?type=all&sort=publishDate_desc&additional_status=normative
(gazette of normative acts). Document view pages: /ka/document/view/{id}?publication=N.
PDF download: /ka/document/download/{id}/{publication}/ge/pdf (born-digital Georgian PDF).

Polite: sequential, 4-8 s delays per host via common.polite_get; 3 samples max.
Usage: python matsne_parser.py [--samples 3]
"""
import argparse
import json
import os
import re

from common import polite_get, verify_text_layer
from dspace_source import download_pdf

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(HERE, "samples", "matsne")
RESULTS_DIR = os.path.join(HERE, "results")

SEARCH_URL = ("https://www.matsne.gov.ge/ka/document/search"
              "?type=all&sort=publishDate_desc&additional_status=normative")
VIEW_RE = re.compile(r'/ka/document/view/(\d+)(?:\?publication=(\d+))?')
DOWNLOAD_RE = re.compile(r'(/ka/document/download/\d+/\d+/ge/pdf)')


def enumerate_documents(limit=10):
    """Return list of (doc_id, publication) from the search page."""
    resp = polite_get(SEARCH_URL)
    if resp.status_code != 200:
        raise RuntimeError(f"search page HTTP {resp.status_code}")
    seen = []
    for doc_id, pub in VIEW_RE.findall(resp.text):
        pair = (doc_id, pub or "0")
        if pair not in seen:
            seen.append(pair)
        if len(seen) >= limit:
            break
    return seen


def find_download_link(view_url):
    resp = polite_get(view_url)
    if resp.status_code != 200:
        return None, f"view HTTP {resp.status_code}"
    m = DOWNLOAD_RE.search(resp.text)
    if m:
        return "https://www.matsne.gov.ge" + m.group(1), None
    # fallback: construct from view URL
    m2 = re.search(r'/ka/document/view/(\d+)\?publication=(\d+)', view_url)
    if m2:
        return f"https://www.matsne.gov.ge/ka/document/download/{m2.group(1)}/{m2.group(2)}/ge/pdf", None
    return None, "no download link on view page"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=3)
    args = ap.parse_args()

    result = {"site": "Matsne — Legislative Herald of Georgia (matsne.gov.ge)",
              "records_enumerated": 0, "pdfs_downloaded": 0,
              "text_layer_verified": 0, "samples": [], "errors": []}
    try:
        docs = enumerate_documents(limit=8)
    except Exception as e:  # noqa: BLE001
        result["errors"].append(f"enumerate: {e!r}")
        docs = []
    result["records_enumerated"] = len(docs)

    for doc_id, pub in docs:
        if result["pdfs_downloaded"] >= args.samples:
            break
        view_url = f"https://www.matsne.gov.ge/ka/document/view/{doc_id}?publication={pub}"
        pdf_url, err = find_download_link(view_url)
        if not pdf_url:
            result["errors"].append(f"doc {doc_id}: {err}")
            continue
        try:
            dl = download_pdf(pdf_url, SAMPLES_DIR, "matsne", max_bytes=25 * 1024 * 1024)
        except Exception as e:  # noqa: BLE001
            result["errors"].append(f"download {pdf_url}: {e!r}")
            continue
        if not dl["ok"]:
            result["errors"].append(f"download {pdf_url}: {dl.get('error')}")
            continue
        result["pdfs_downloaded"] += 1
        check = verify_text_layer(dl["path"])
        result["samples"].append({"doc_id": doc_id, "publication": pub, "pdf_url": pdf_url,
                                  "path": dl["path"], "bytes": dl["bytes"], "text_layer": check})
        if check["ok"]:
            result["text_layer_verified"] += 1

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "matsne.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=True, indent=1))
    print(f"RESULT_SAVED {out}")


if __name__ == "__main__":
    main()