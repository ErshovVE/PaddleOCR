"""Narodna skupstina Srbije (parlament.gov.rs).

Adopted laws and acts; born-digital PDFs in Cyrillic.
Landing page lists archive PDFs directly, e.g.
/upload/archive/files/cir/pdf/ostala_akta/15_saziv/RS66-26.pdf
Strategy: collect .pdf links from landing (and one archive page if present),
download N_TARGET samples, verify text layer.
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _common import polite_get, looks_like_pdf, pdf_text_report, save_pdf  # noqa: E402

BASE = "https://www.parlament.gov.rs"
OUT = os.path.join(os.path.dirname(__file__), "..", "samples", "parlament")
N_TARGET = 3


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    r = polite_get(BASE + "/", timeout=60)
    if r is None or r.status_code != 200:
        print(f"PARLAMENT: landing failed ({r.status_code if r is not None else 'no response'})")
        return
    pdfs = []
    for m in re.finditer(r'href="([^"]*\.pdf[^"]*)"', r.text, re.I):
        href = m.group(1).split("#")[0]
        if href.startswith("/"):
            href = BASE + href
        if href not in pdfs:
            pdfs.append(href)
    print(f"found {len(pdfs)} PDF links on landing")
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
        path = os.path.join(OUT, os.path.basename(pdf_url))
        save_pdf(r.content, path)
        rep = pdf_text_report(r.content)
        print(f"  saved {path} ({len(r.content)//1024} KB) pages={rep['pages']} "
              f"text_chars={rep['text_chars']} ok={rep['ok']}")
        if rep["ok"]:
            verified += 1
            print(f"    sample: {rep['sample_text'][:90]!r}")
    print(f"PARLAMENT RESULT: downloaded={got} text_layer_verified={verified}")


if __name__ == "__main__":
    main()