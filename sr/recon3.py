"""Recon pass 3: dump internal navigation links of each site's landing page
to find listing/archive pages, plus one polite retry of publikacije.stat.gov.rs.

Run with: sr/.venv/Scripts/python.exe sr/recon3.py
"""
from __future__ import annotations

import os
import re
import sys
from urllib.parse import urljoin, urlparse

sys.path.insert(0, os.path.dirname(__file__))
from _common import polite_get  # noqa: E402

SITES = [
    ("pravno-informacioni-sistem", "https://pravno-informacioni-sistem.rs/"),
    ("skupstina-novisad", "https://skupstina.novisad.rs/sluzbeni-list/"),
    ("tehnis", "http://tehnis.privreda.gov.rs/"),
    ("dri", "https://www.dri.rs/"),
    ("doiserbia", "https://doiserbia.nb.rs/"),
    ("phaidrabg", "https://phaidrabg.bg.ac.rs/"),
    ("digitalna-nb", "https://digitalna.nb.rs/"),
]


def dump_links(base: str, text: str, limit: int = 40) -> None:
    host = urlparse(base).netloc
    seen = []
    for m in re.finditer(r'href="([^"]+)"', text):
        href = m.group(1)
        if href.startswith(("#", "mailto:", "javascript:")):
            continue
        full = urljoin(base, href)
        u = urlparse(full)
        if u.netloc and host.split(":")[0] not in u.netloc and u.netloc != host:
            continue
        if full not in seen:
            seen.append(full)
        if len(seen) >= limit:
            break
    for s in seen:
        print(f"    {s}")


def main() -> None:
    # second (and last) iteration for the 403 site
    print("\n=== stat-publikacije retry (iteration 2)")
    r = polite_get("https://publikacije.stat.gov.rs/", timeout=45,
                   headers={"Accept": "text/html,application/xhtml+xml"})
    print(f"  status={r.status_code if r else 'GAVE UP'}")

    for name, url in SITES:
        print(f"\n=== {name}: {url}")
        r = polite_get(url, timeout=45)
        if r is None or r.status_code != 200:
            print(f"  failed: {r.status_code if r else 'gave up'}")
            continue
        dump_links(url, r.text)


if __name__ == "__main__":
    main()