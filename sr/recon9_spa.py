"""Recon pravno-informacioni-sistem.rs (Vue SPA) and phaidrabg.bg.ac.rs (Angular SPA).

Goal: find the underlying JSON/API endpoints or direct PDF links from the SPA
shell HTML (script bundles, API URLs, JSON config). Static probe only, polite.
"""
from __future__ import annotations

import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import polite_get

targets = {
    "pravno": [
        "https://www.pravno-informacioni-sistem.rs/",
        "https://www.pravno-informacioni-sistem.rs/sitemap.xml",
    ],
    "phaidrabg": [
        "https://phaidrabg.bg.ac.rs/",
        "https://phaidrabg.bg.ac.rs/sitemap.xml",
        "https://services.phaidrabg.bg.ac.rs/search/solr",
    ],
}

API_HINT = re.compile(r"(?:https?://[^\"'\s<>]+|/[A-Za-z0-9_\-./]*(?:api|solr|rest|json|oai)[A-Za-z0-9_\-./?=&:]*)", re.I)

for name, urls in targets.items():
    for url in urls:
        print("=" * 70)
        print(f"[{name}] GET {url}")
        r = polite_get(url, timeout=30)
        if r is None:
            print("  -> gave up")
            continue
        print(f"  status={r.status_code} ct={r.headers.get('Content-Type')} len={len(r.content)}")
        if r.status_code != 200:
            continue
        text = r.text
        # find script srcs and interesting URLs
        scripts = re.findall(r'<script[^>]+src="([^"]+)"', text)
        print("  scripts:", scripts[:10])
        hits = set()
        for m in API_HINT.findall(text):
            if any(k in m.lower() for k in ("api", "solr", "rest", "json", "oai", "pdf")):
                hits.add(m)
        for h in sorted(hits)[:25]:
            print("  hint:", h)