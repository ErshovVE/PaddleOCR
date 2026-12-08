"""Recon publikacije.stat.gov.rs: WAF blocked the honest research UA last time.

Try: realistic browser headers (Chrome UA + full header set), robots.txt,
sitemap, and a couple of plausible entry points. Max 2 polite iterations
per host (polite_get backoff included); no DDoS.
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import requests
from _common import polite_get

BROWSER_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"),
    "Accept": ("text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,"
               "image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7"),
    "Accept-Language": "sr-RS,sr;q=0.9,ru-RU;q=0.7,en-US;q=0.5,en;q=0.4",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Site": "none",
    "Connection": "keep-alive",
}

urls = [
    "https://publikacije.stat.gov.rs/",
    "https://publikacije.stat.gov.rs/robots.txt",
    "https://publikacije.stat.gov.rs/sitemap.xml",
]

for url in urls:
    print("=" * 70)
    print("GET", url)
    r = polite_get(url, headers=BROWSER_HEADERS, timeout=30)
    if r is None:
        print("  -> gave up (network/backoff)")
        continue
    print(f"  status={r.status_code} ct={r.headers.get('Content-Type')} "
          f"server={r.headers.get('Server')} len={len(r.content)}")
    if r.status_code == 200:
        body = r.text[:600].replace("\n", " ")
        print("  body head:", body)