"""Recon pass 6: final structure probes.

- doiserbia: article page (absolute URL) -> PDF download pattern
- tehnis: /dokumenti.html -> downloadable PDFs
- pravno/digitalna/phaidrabg: sitemap.xml probes + phaidrabg API grep

Run with the doc-generator venv python.
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _common import polite_get  # noqa: E402


def head(name: str, url: str) -> str:
    print(f"\n=== {name}: {url}")
    r = polite_get(url, timeout=60)
    if r is None or r.status_code != 200:
        print(f"  failed: {r.status_code if r else 'gave up'}")
        return ""
    print(f"  status={r.status_code} bytes={len(r.content)} ct={r.headers.get('Content-Type','')[:40]}")
    return r.text


def main() -> None:
    # 1. doiserbia article page
    text = head("doiserbia-article",
                "https://doiserbia.nb.rs/Article.aspx?id=0352-90290304205E")
    if text:
        pdfs = re.findall(r'href="([^"]*\.pdf[^"]*)"', text, re.I)
        dl = re.findall(r'href="([^"]*(?:download|Download|pdf)[^"]*)"', text)
        print(f"  pdf links: {list(dict.fromkeys(pdfs))[:8]}")
        print(f"  download-ish links: {list(dict.fromkeys(dl))[:10]}")

    # 2. tehnis documents page
    text = head("tehnis-dokumenti", "http://tehnis.privreda.gov.rs/dokumenti.html")
    if text:
        pdfs = []
        for m in re.finditer(r'href="([^"]*\.pdf[^"]*)"', text, re.I):
            if m.group(1) not in pdfs:
                pdfs.append(m.group(1))
        print(f"  pdf links: {len(pdfs)}")
        for p in pdfs[:12]:
            print(f"    {p}")

    # 3. sitemaps
    for name, url in (
        ("pravno-sitemap", "https://pravno-informacioni-sistem.rs/sitemap.xml"),
        ("digitalna-sitemap", "https://digitalna.nb.rs/sitemap.xml"),
        ("phaidrabg-sitemap", "https://phaidrabg.bg.ac.rs/sitemap.xml"),
    ):
        text = head(name, url)
        if text:
            locs = re.findall(r"<loc>([^<]+)</loc>", text)
            print(f"  <loc> count: {len(locs)}; first: {locs[:5]}")

    # 4. phaidrabg collection page: grep for API/search endpoints
    text = head("phaidrabg-collection2", "https://phaidrabg.bg.ac.rs/view/o:25140")
    if text:
        eps = re.findall(r'["\']([^"\']*(?:/rest|/api|/search|searchservice|oai)[^"\']*)["\']',
                         text, re.I)
        print(f"  api-ish strings: {list(dict.fromkeys(eps))[:15]}")


if __name__ == "__main__":
    main()