"""Recon pass 4: iteration-2 probes of specific listing pages; print PDF links.

Run with: sr/.venv/Scripts/python.exe sr/recon4.py
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _common import polite_get  # noqa: E402

PROBES = [
    ("novisad-2025", "https://skupstina.novisad.rs/sluzbeni-listovi-2025/"),
    ("dri-izvestaji", "https://www.dri.rs/konacni-izvestaji-o-reviziji"),
    ("tehnis-propisi", "http://tehnis.privreda.gov.rs/tehnicki-propisi/tehnickipropisi.html"),
    ("doiserbia-journal", "https://doiserbia.nb.rs/journal.aspx?issn=0352-9029"),
    ("phaidrabg-oai-sets", "https://phaidrabg.bg.ac.rs/oai?verb=ListSets"),
    ("digitalna-view", "https://digitalna.nb.rs/view/URN:NB:RS:ND_19A5B4348B8BA81734232BE4EA3E44BD"),
    ("pravno-landing-raw", "https://pravno-informacioni-sistem.rs/"),
]


def show(name: str, url: str, pdf_only: bool = True) -> None:
    print(f"\n=== {name}: {url}")
    r = polite_get(url, timeout=60)
    if r is None:
        print("  GAVE UP")
        return
    print(f"  status={r.status_code} bytes={len(r.content)} final={r.url}")
    text = r.text
    if "oai?" in url:  # OAI-PMH XML: show raw excerpt
        print(f"  raw excerpt: {text[:1500]!r}")
        return
    if not pdf_only:
        # for the pravno landing: show any link-ish markup
        for pat in (r'href=[\'"]?([^\'"\s>]+)', r'url\(([^)]+)\)', r'location[^;]{0,120}'):
            hits = re.findall(pat, text, re.I)
            print(f"  pattern {pat!r}: {len(hits)} hits")
            for h in hits[:15]:
                print(f"    {h.strip()[:140]}")
        body = re.sub(r"<script.*?</script>", " ", text, flags=re.S | re.I)
        body = re.sub(r"<[^>]+>", " ", body)
        body = re.sub(r"\s+", " ", body).strip()
        print(f"  body text: {body[:600]!r}")
        return
    pdfs = []
    for m in re.finditer(r'href="([^"]+)"', text):
        href = m.group(1)
        if ".pdf" in href.lower() or "/download" in href.lower() or "bitstream" in href.lower():
            if href not in pdfs:
                pdfs.append(href)
    print(f"  pdf/download links: {len(pdfs)}")
    for p in pdfs[:15]:
        print(f"    {p}")
    if not pdfs:
        # print internal links for manual inspection
        links = []
        for m in re.finditer(r'href="([^"]+)"', text):
            h = m.group(1)
            if not h.startswith(("#", "mailto:", "javascript:")) and h not in links:
                links.append(h)
        print(f"  other links ({len(links)}):")
        for l in links[:25]:
            print(f"    {l[:140]}")


def main() -> None:
    for name, url in PROBES:
        show(name, url, pdf_only=(name != "pravno-landing-raw"))


if __name__ == "__main__":
    main()