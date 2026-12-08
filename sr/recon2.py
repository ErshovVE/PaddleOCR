"""Recon pass 2: probe the 8 remaining Serbian sources from KA_SR_RESEARCH §1.2.

One polite request per landing page (delays handled by _common), print status,
title and any PDF links found. No downloads here - just structure discovery.
Run with: sr/.venv/Scripts/python.exe sr/recon2.py
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _common import polite_get  # noqa: E402

SITES = [
    ("pravno-informacioni-sistem", "https://www.pravno-informacioni-sistem.rs/"),
    ("skupstina-novisad", "https://skupstina.novisad.rs/"),
    ("tehnis", "http://tehnis.privreda.gov.rs/"),
    ("stat-publikacije", "https://publikacije.stat.gov.rs/"),
    ("dri", "https://www.dri.rs/"),
    ("doiserbia", "https://doiserbia.nb.rs/"),
    ("phaidrabg", "https://phaidrabg.bg.ac.rs/"),
    ("digitalna-nb", "https://digitalna.nb.rs/"),
]


def main() -> None:
    for name, url in SITES:
        print(f"\n=== {name}: {url}")
        r = polite_get(url, timeout=45)
        if r is None:
            print("  GAVE UP (network/403/429)")
            continue
        print(f"  status={r.status_code} final_url={r.url} bytes={len(r.content)}")
        ct = r.headers.get("Content-Type", "")
        print(f"  content-type={ct}")
        if "html" not in ct and not r.text[:200].lstrip().startswith("<"):
            print(f"  not html: {r.content[:80]!r}")
            continue
        title = re.search(r"<title[^>]*>(.*?)</title>", r.text, re.I | re.S)
        if title:
            print(f"  title: {title.group(1).strip()[:120]!r}")
        pdfs = re.findall(r'href="([^"]*\.pdf[^"]*)"', r.text, re.I)
        print(f"  pdf links on landing: {len(pdfs)}")
        for p in pdfs[:8]:
            print(f"    {p}")
        # common listing hints
        for hint in ("arhiv", "sluzbeni", "publikacije", "publications",
                     "kolekcije", "collections", "catalog"):
            links = re.findall(rf'href="([^"]*{hint}[^"]*)"', r.text, re.I)
            if links:
                print(f"  hint '{hint}': {links[:4]}")


if __name__ == "__main__":
    main()