"""Narodna skupstina Srbije (parlament.gov.rs).

Adopted laws and acts; born-digital PDFs in Cyrillic.
Landing page lists archive PDFs directly, e.g.
/upload/archive/files/cir/pdf/ostala_akta/15_saziv/RS66-26.pdf
Strategy: collect .pdf links from landing (and one archive page if present),
download N_TARGET samples, verify text layer.
"""
from __future__ import annotations

import html
import os
import re
import sys
from urllib.parse import urljoin

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _common import fetch_pdf_bytes, polite_get, pdf_text_report, save_pdf  # noqa: E402

BASE = "https://www.parlament.gov.rs"
OUT = os.path.join(os.path.dirname(__file__), "..", "samples", "parlament")
N_TARGET = 3
MAX_BYTES = 30 * 1024 * 1024


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    r = polite_get(BASE + "/", timeout=60)
    if r is None or r.status_code != 200:
        print(f"PARLAMENT: landing failed ({r.status_code if r is not None else 'no response'})")
        return
    pdfs = []
    for m in re.finditer(r'href="([^"]*\.pdf[^"]*)"', r.text, re.I):
        href = urljoin(r.url, html.unescape(m.group(1)).split("#")[0])
        if href not in pdfs:
            pdfs.append(href)
    print(f"found {len(pdfs)} PDF links on landing")
    got = verified = 0
    for pdf_url in pdfs:
        if got >= N_TARGET:
            break
        data, err = fetch_pdf_bytes(pdf_url, MAX_BYTES, timeout=180)
        if data is None:
            print(f"  failed ({err}): {pdf_url}")
            continue
        got += 1
        path = os.path.join(OUT, os.path.basename(pdf_url))
        save_pdf(data, path)
        rep = pdf_text_report(data)
        print(f"  saved {path} ({len(data)//1024} KB) pages={rep['pages']} "
              f"text_chars={rep['text_chars']} ok={rep['ok']}")
        if rep["ok"]:
            verified += 1
            print(f"    sample: {rep['sample_text'][:90]!r}")
    print(f"PARLAMENT RESULT: downloaded={got} text_layer_verified={verified}")


if __name__ == "__main__":
    main()