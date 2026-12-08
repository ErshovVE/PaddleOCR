"""Recon pass 5: structure questions for the remaining sites.

- doiserbia: issue page -> article links -> PDF pattern
- digitalna: view page -> iframe/stream/download links
- phaidrabg: OAI ListIdentifiers + collection view page
- tehnis: standardization page -> SRPS standards PDFs?
- pravno: extract JS bundle URLs from landing, grep one for API endpoints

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
    print(f"  status={r.status_code} bytes={len(r.content)}")
    return r.text


def main() -> None:
    # 1. doiserbia: one issue page
    text = head("doiserbia-issue", "https://doiserbia.nb.rs/issue.aspx?issueid=918")
    if text:
        arts = []
        for m in re.finditer(r'href="([^"]*(?:article|Article|download|pdf)[^"]*)"', text):
            if m.group(1) not in arts:
                arts.append(m.group(1))
        print(f"  article/download links: {arts[:12]}")
        if arts:
            art_url = arts[0]
            if art_url.startswith("/"):
                art_url = "https://doiserbia.nb.rs" + art_url
            t2 = head("doiserbia-article", art_url)
            if t2:
                pdfs = re.findall(r'href="([^"]*\.pdf[^"]*)"', t2, re.I)
                dl = re.findall(r'href="([^"]*(?:download|Download)[^"]*)"', t2)
                print(f"  pdf links: {pdfs[:6]}")
                print(f"  download links: {dl[:6]}")

    # 2. digitalna: view page - look for viewer/stream markup
    text = head("digitalna-view2",
                "https://digitalna.nb.rs/view/URN:NB:RS:ND_19A5B4348B8BA81734232BE4EA3E44BD")
    if text:
        for pat in (r'<iframe[^>]*src="([^"]+)"', r'(stream[^"\'<> ]{0,120})',
                    r'(URN:NB[^"\'<> ]{0,80})', r'src="([^"]+)"'):
            hits = re.findall(pat, text, re.I)
            if hits:
                uniq = list(dict.fromkeys(h.strip() for h in hits))
                print(f"  {pat!r}: {uniq[:8]}")

    # 3. phaidrabg: OAI ListIdentifiers (small) and collection page
    head("phaidrabg-oai-idents",
         "https://phaidrabg.bg.ac.rs/oai?verb=ListIdentifiers"
         "&metadataPrefix=oai_dc&set=o_25140")
    head("phaidrabg-collection", "https://phaidrabg.bg.ac.rs/view/o:25140")

    # 4. tehnis: standardization page
    text = head("tehnis-standardizacija",
                "http://tehnis.privreda.gov.rs/infrastruktura-kvaliteta/standardizacija.html")
    if text:
        links = []
        for m in re.finditer(r'href="([^"]+)"', text):
            h = m.group(1)
            if re.search(r"(srps|standard|pdf|dokument|propis)", h, re.I) and h not in links:
                links.append(h)
        print(f"  standards/doc links: {links[:12]}")

    # 5. pravno: JS bundles from landing
    text = head("pravno-scripts", "https://pravno-informacioni-sistem.rs/")
    if text:
        scripts = re.findall(r'<script[^>]*src="([^"]+)"', text)
        print(f"  scripts: {scripts[:10]}")
        app = [s for s in scripts if "app" in s or "main" in s]
        if app:
            url = app[0] if app[0].startswith("http") else \
                "https://pravno-informacioni-sistem.rs" + app[0]
            t2 = polite_get(url, timeout=60)
            if t2 is not None and t2.status_code == 200:
                eps = re.findall(r'["\'](/?(?:api|API)[^"\']{2,80})["\']', t2.text)
                eps = list(dict.fromkeys(eps))
                print(f"  api-ish endpoints in {url.split('/')[-1]}: {eps[:15]}")
                gl = re.findall(r'["\']([^"\']*[Gg]lasnik[^"\']{0,60})["\']', t2.text)
                print(f"  'glasnik' strings: {list(dict.fromkeys(gl))[:10]}")


if __name__ == "__main__":
    main()