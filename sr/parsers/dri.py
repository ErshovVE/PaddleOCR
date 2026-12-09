"""Drzavna revizorska institucija (dri.rs) - State Audit Institution.

Structure found by recon:
  - reports listing: /konacni-izvestaji-o-reviziji
  - report PDFs:     /storage/newaudits/{year}-{n}-{name}.pdf (spaces in names)

Downloads N_TARGET sample reports and verifies the text layer (pypdfium2).
Run with the doc-generator venv python (pypdfium2 5.13.0 already there).
"""
from __future__ import annotations

import html
import os
import re
import sys
from urllib.parse import urljoin, quote

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _common import fetch_pdf_bytes, polite_get, pdf_text_report, save_pdf  # noqa: E402

BASE = "https://www.dri.rs"
OUT = os.path.join(os.path.dirname(__file__), "..", "samples", "dri")
N_TARGET = 3
MAX_BYTES = 30 * 1024 * 1024


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    r = polite_get(f"{BASE}/konacni-izvestaji-o-reviziji", timeout=60)
    if r is None or r.status_code != 200:
        print("DRI: reports listing failed")
        return
    pdfs = []
    for m in re.finditer(r'href="([^"]*\.pdf[^"]*)"', r.text, re.I):
        href = urljoin(r.url, html.unescape(m.group(1)))
        if "/storage/" in href and href not in pdfs:
            pdfs.append(href)
    print(f"DRI: found {len(pdfs)} report PDF links")
    got = verified = 0
    for pdf_url in pdfs:
        if got >= N_TARGET:
            break
        # spaces/Cyrillic in filenames: quote the path safely
        safe_url = quote(pdf_url, safe=":/?&=%()+,;'@~")
        data, err = fetch_pdf_bytes(safe_url, MAX_BYTES, timeout=180)
        if data is None:
            print(f"  failed ({err}): {pdf_url}")
            continue
        got += 1
        name = os.path.basename(pdf_url).replace(" ", "_")
        path = os.path.join(OUT, name)
        save_pdf(data, path)
        rep = pdf_text_report(data)
        print(f"  saved {path} ({len(data)//1024} KB) pages={rep['pages']} "
              f"chars={rep['text_chars']} quality={rep['quality']}")
        if rep["quality"] == "clean":
            verified += 1
            print(f"    sample: {rep['sample_text'][:100]!r}")
    print(f"DRI RESULT: downloaded={got} clean_text_layer={verified}")


if __name__ == "__main__":
    main()