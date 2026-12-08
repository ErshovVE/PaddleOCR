"""TEHNIS (tehnis.privreda.gov.rs) - technical legislation & standards portal.

Structure found by recon:
  - documents listing: /dokumenti.html  (~160 PDF links)
  - PDFs served via:   /sw4i/download/files/article/{name}.pdf?id={n}

Downloads N_TARGET sample documents (laws preferred) and verifies the text
layer with pypdfium2. Run with the doc-generator venv python.
"""
from __future__ import annotations

import os
import re
import sys
from urllib.parse import urljoin

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _common import polite_get, looks_like_pdf, pdf_text_report, save_pdf  # noqa: E402

BASE = "http://tehnis.privreda.gov.rs"
OUT = os.path.join(os.path.dirname(__file__), "..", "samples", "tehnis")
N_TARGET = 3


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    r = polite_get(f"{BASE}/dokumenti.html", timeout=60)
    if r is None or r.status_code != 200:
        print("TEHNIS: documents page failed")
        return
    pdfs = []
    for m in re.finditer(r'href="([^"]*\.pdf[^"]*)"', r.text, re.I):
        href = urljoin(r.url, m.group(1))
        if href not in pdfs:
            pdfs.append(href)
    print(f"TEHNIS: found {len(pdfs)} document PDF links")
    # prefer laws (Zakon/Uredba) for dataset value
    preferred = [p for p in pdfs if re.search(r"(Zakon|Uredba|Pravilnik)", p, re.I)]
    ordered = preferred + [p for p in pdfs if p not in preferred]
    got = verified = 0
    used_names = set()
    for pdf_url in ordered:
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
        base_name = os.path.basename(pdf_url.split("?")[0])
        name = base_name.replace(" ", "_")
        while name in used_names:
            name = "x" + name
        used_names.add(name)
        path = os.path.join(OUT, name)
        save_pdf(r.content, path)
        rep = pdf_text_report(r.content)
        print(f"  saved {path} ({len(r.content)//1024} KB) pages={rep['pages']} "
              f"chars={rep['text_chars']} quality={rep['quality']}")
        if rep["quality"] == "clean":
            verified += 1
            print(f"    sample: {rep['sample_text'][:100]!r}")
    print(f"TEHNIS RESULT: downloaded={got} clean_text_layer={verified}")


if __name__ == "__main__":
    main()