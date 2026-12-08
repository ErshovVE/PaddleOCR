"""Recon: check robots.txt + landing pages of candidate Serbian PDF sources."""
import sys
sys.path.insert(0, "sr")
from _common import polite_get

URLS = [
    "https://statisticaloffice.gov.rs/",
    "https://www.dnk.rs/",
    "https://www.parlament.rs/",
    "https://openjournal.rs/",
    "https://www.rastko.org.rs/",
    "https://scara.bg.ac.rs/",
    "https://www.zip.gov.rs/",
]

for u in URLS:
    print("=" * 70)
    print("SITE:", u)
    r = polite_get(u, timeout=30)
    if r is None:
        print("  -> unreachable/gave up")
        continue
    print(f"  status={r.status_code} final={r.url} ctype={r.headers.get('Content-Type','')}")
    if r.status_code == 200 and "html" in r.headers.get("Content-Type", "").lower():
        txt = r.text
        # print title + first links with .pdf
        import re
        m = re.search(r"<title[^>]*>(.*?)</title>", txt, re.S | re.I)
        print("  title:", (m.group(1).strip()[:120] if m else "?"))
        pdfs = re.findall(r'href="([^"]*\.pdf[^"]*)"', txt, re.I)
        print(f"  inline pdf links: {len(pdfs)}; sample: {pdfs[:3]}")