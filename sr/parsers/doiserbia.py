"""doiSerbia (doiserbia.nb.rs) - open-access journals of the National Library.

Structure found by recon:
  - journal page:   /journal.aspx?issn={issn}  -> issue links /issue.aspx?issueid={id}
  - issue page:     article links /Article.aspx?id={artid}
  - article page:   full-text link  ft.aspx?id={artid}  (PDF or HTML full text)

Downloads up to N_TARGET full texts (PDF preferred) and verifies the text
layer with pypdfium2. Run with the doc-generator venv python.
"""
from __future__ import annotations

import os
import re
import sys
from urllib.parse import urljoin

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _common import polite_get, looks_like_pdf, pdf_text_report, save_pdf  # noqa: E402

BASE = "https://doiserbia.nb.rs"
OUT = os.path.join(os.path.dirname(__file__), "..", "samples", "doiserbia")
N_TARGET = 2
ISSN = "0352-9029"


def find_pdf_or_text(url: str, label: str) -> bool:
    """Fetch an ft.aspx full-text URL; save if PDF, report if HTML. True if saved."""
    r = polite_get(url, timeout=180)
    if r is None:
        print(f"  {label}: gave up")
        return False
    if looks_like_pdf(r):
        if len(r.content) > 30 * 1024 * 1024:
            print(f"  {label}: too large, skip")
            return False
        name = re.sub(r"[^A-Za-z0-9._-]", "_", label) + ".pdf"
        path = os.path.join(OUT, name)
        save_pdf(r.content, path)
        rep = pdf_text_report(r.content)
        print(f"  {label}: PDF saved {path} ({len(r.content)//1024} KB) "
              f"pages={rep['pages']} chars={rep['text_chars']} quality={rep['quality']}")
        if rep["quality"] == "clean":
            print(f"    sample: {rep['sample_text'][:100]!r}")
        return True
    ct = r.headers.get("Content-Type", "")
    print(f"  {label}: not a PDF (ct={ct}, {len(r.content)} bytes) - HTML full text, no download")
    return False


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    r = polite_get(f"{BASE}/journal.aspx?issn={ISSN}", timeout=60)
    if r is None or r.status_code != 200:
        print("DOISERBIA: journal page failed")
        return
    issues = []
    for m in re.finditer(r'href="([^"]*issue\.aspx\?issueid=\d+[^"]*)"', r.text, re.I):
        u = urljoin(r.url, m.group(1))
        if u not in issues:
            issues.append(u)
    print(f"DOISERBIA: journal {ISSN} has {len(issues)} issue links")
    if not issues:
        return
    r = polite_get(issues[0], timeout=60)
    if r is None or r.status_code != 200:
        print("DOISERBIA: issue page failed")
        return
    arts = []
    for m in re.finditer(r'href="([^"]*Article\.aspx\?id=[^"]+)"', r.text, re.I):
        u = urljoin(r.url, m.group(1))
        if u not in arts:
            arts.append(u)
    print(f"DOISERBIA: issue has {len(arts)} article links")
    got = 0
    for art_url in arts:
        if got >= N_TARGET:
            break
        m = re.search(r"id=([^&]+)", art_url)
        if not m:
            continue
        artid = m.group(1)
        ft = f"{BASE}/ft.aspx?id={artid}"
        if find_pdf_or_text(ft, f"article {artid}"):
            got += 1
    print(f"DOISERBIA RESULT: pdf_downloaded={got} of target {N_TARGET}")


if __name__ == "__main__":
    main()