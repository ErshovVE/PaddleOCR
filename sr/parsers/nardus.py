"""NaRDuS (National repository of Serbian dissertations, nardus.mpn.gov.rs).

DSpace repository. Strategy:
1. OAI-PMH ListRecords (oai_dc) to enumerate dissertations.
2. For each record take the dc.identifier handle URL, fetch the item page,
   find a primary .pdf bitstream link.
3. Download 2-3 PDFs (skip files > 25 MB to keep samples small) and verify
   the text layer with pypdf.
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from _common import polite_get, looks_like_pdf, pdf_text_report, save_pdf  # noqa: E402

BASE = "https://nardus.mpn.gov.rs"
OAI = f"{BASE}/oai/request"
OUT = os.path.join(os.path.dirname(__file__), "..", "samples", "nardus")
MAX_SIZE = 25 * 1024 * 1024
N_TARGET = 3

NS = {"oai": "http://www.openarchives.org/OAI/2.0/",
      "dc": "http://purl.org/dc/elements/1.1/",
      "ois": "http://www.openarchives.org/OAI/2.0/oai-identifier"}


def oai_records(limit_pages=2):
    """Yield (handle_url, title) from OAI-PMH ListRecords, up to limit_pages of 100."""
    from lxml import etree
    OAI_NS = "{http://www.openarchives.org/OAI/2.0/}"
    DC_NS = "{http://purl.org/dc/elements/1.1/}"
    url = f"{OAI}?verb=ListRecords&metadataPrefix=oai_dc"
    page = 0
    while url and page < limit_pages:
        r = polite_get(url, timeout=60)
        if r is None or r.status_code != 200:
            print(f"  OAI page failed: {r.status_code if r is not None else 'no response'}")
            return
        root = etree.fromstring(r.content)
        lr = root.find(OAI_NS + "ListRecords")
        if lr is None:
            print("  no ListRecords element")
            return
        for rec in lr.findall(OAI_NS + "record"):
            ident = rec.find(OAI_NS + "header/" + OAI_NS + "identifier")
            title = rec.find(".//" + DC_NS + "title")
            if ident is not None and ident.text:
                handle = ident.text.strip()
                # handle like oai:nardus.mpn.gov.rs:1234/5678 -> URL
                m = re.match(r"oai:[^:]+:(.+)", handle)
                hpath = m.group(1) if m else handle
                t = (title.text or "").strip()[:100] if title is not None else ""
                yield f"{BASE}/handle/{hpath}", t
        nxt = root.find(".//" + OAI_NS + "resumptionToken")
        url = f"{OAI}?verb=ListRecords&resumptionToken={nxt.text}" if nxt is not None and nxt.text else None
        page += 1


def find_pdf_link(item_url: str) -> str | None:
    r = polite_get(item_url, timeout=60)
    if r is None or r.status_code != 200:
        return None
    for m in re.finditer(r'href="([^"]*\.pdf[^"]*)"', r.text, re.I):
        href = m.group(1)
        if "bitstream" in href or "download" in href or "jspui" in href:
            return href if href.startswith("http") else BASE + href
    return None


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    got = verified = 0
    for handle_url, title in oai_records():
        if got >= N_TARGET:
            break
        print(f"record: {handle_url} | {title}")
        pdf_url = find_pdf_link(handle_url)
        if not pdf_url:
            print("  no PDF link found, next record")
            continue
        r = polite_get(pdf_url, timeout=300)
        if r is None or not looks_like_pdf(r):
            print("  download failed, next record")
            continue
        if len(r.content) > MAX_SIZE:
            print(f"  too large ({len(r.content)//1024//1024} MB), skipping")
            continue
        path = os.path.join(OUT, f"nardus_{got+1}.pdf")
        save_pdf(r.content, path)
        got += 1
        rep = pdf_text_report(r.content)
        print(f"  saved {path} pages={rep['pages']} text_chars={rep['text_chars']} ok={rep['ok']}")
        if rep["ok"]:
            verified += 1
            print(f"  sample text: {rep['sample_text'][:120]!r}")
    print(f"NARDUS RESULT: downloaded={got} text_layer_verified={verified}")


if __name__ == "__main__":
    main()