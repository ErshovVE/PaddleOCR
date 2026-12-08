"""Sluzbeni list grada Novog Sada (skupstina.novisad.rs).

City gazette of Novi Sad, WordPress site. Structure found by recon:
  - per-year pages: /sluzbeni-listovi-{year}/
  - issue PDFs:     /wp-content/uploads/{yyyy}/{mm}/Sl-{num}-{year}.pdf

Downloads N_TARGET sample issues and verifies the text layer (pypdfium2).
Run with the doc-generator venv python (pypdfium2 5.13.0 already there).
"""
from __future__ import annotations

import os
import re
import sys
from urllib.parse import urljoin

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _common import polite_get, looks_like_pdf, pdf_text_report, save_pdf  # noqa: E402

BASE = "https://skupstina.novisad.rs"
OUT = os.path.join(os.path.dirname(__file__), "..", "samples", "skupstina-novisad")
N_TARGET = 3
YEAR = "2025"


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    r = polite_get(f"{BASE}/sluzbeni-listovi-{YEAR}/", timeout=60)
    if r is None or r.status_code != 200:
        print(f"NOVISAD: year page {YEAR} failed")
        return
    pdfs = []
    for m in re.finditer(r'href="([^"]*\.pdf[^"]*)"', r.text, re.I):
        href = urljoin(r.url, m.group(1))
        # gazette issues only (Sl-NN), skip registers/other uploads
        if re.search(r"Sl-\d+", href) and href not in pdfs:
            pdfs.append(href)
    print(f"NOVISAD: found {len(pdfs)} gazette PDF links on {YEAR} page")
    got = verified = 0
    for pdf_url in pdfs:
        if got >= N_TARGET:
            break
        r = polite_get(pdf_url, timeout=180)
        if r is None or not looks_like_pdf(r):
            print(f"  failed: {pdf_url}")
            continue
        if len(r.content) > 30 * 1024 * 1024:
            print(f"  too large, skip: {pdf_url}")
            continue
        got += 1
        name = os.path.basename(pdf_url).replace("%20", "_")
        path = os.path.join(OUT, name)
        save_pdf(r.content, path)
        rep = pdf_text_report(r.content)
        print(f"  saved {path} ({len(r.content)//1024} KB) pages={rep['pages']} "
              f"chars={rep['text_chars']} quality={rep['quality']}")
        if rep["quality"] == "clean":
            verified += 1
            print(f"    sample: {rep['sample_text'][:100]!r}")
    print(f"NOVISAD RESULT: downloaded={got} clean_text_layer={verified}")


if __name__ == "__main__":
    main()