"""Recon pass 7 (final): doiserbia OAI + article markup, digitalna viewer
patterns, phaidrabg solr/object probes. Then these sites are decided.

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
    # doiserbia: OAI-PMH identify + article page raw grep
    text = head("doiserbia-oai", "https://doiserbia.nb.rs/oai?verb=Identify")
    if text:
        print(f"  excerpt: {text[:400]!r}")
    text = head("doiserbia-article2",
                "https://doiserbia.nb.rs/Article.aspx?id=0352-90290304205E")
    if text:
        for pat in (r'href="([^"]+)"[^>]*>[^<]*(?:Preuzmi|Download|PDF)',
                    r'(onclick|window\.open|location\.href)[^;]{0,100}'):
            hits = re.findall(pat, text, re.I)
            if hits:
                print(f"  {pat!r}: {list(dict.fromkeys(str(h) for h in hits))[:8]}")
        # any URL-ish token containing the article id
        toks = re.findall(r'["\']([^"\']*0352-90290304205E[^"\']*)["\']', text)
        print(f"  tokens with article id: {list(dict.fromkeys(toks))[:8]}")

    # digitalna: viewer patterns on one view page
    text = head("digitalna-view3",
                "https://digitalna.nb.rs/view/URN:NB:RS:ND_19A5B4348B8BA81734232BE4EA3E44BD")
    if text:
        for pat in (r'[^"\']*(?:pdf|PDF|iip|librca|server)[^"\']{0,100}'):
            hits = re.findall(pat, text)
            print(f"  pdf/iip-ish: {list(dict.fromkeys(h.strip() for h in hits))[:10]}")

    # phaidrabg: solr search endpoint + one object page guess
    text = head("phaidrabg-solr",
                "https://services.phaidrabg.bg.ac.rs/search/solr?q=*:*&rows=3&wt=json")
    if text:
        print(f"  excerpt: {text[:500]!r}")


if __name__ == "__main__":
    main()