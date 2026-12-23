"""Download Serbian-Latin Službeni list Grada Subotice PDFs (2020-2022).

The site index pages link to the Cyrillic editions (..._cp.pdf), while the
corresponding Latin editions are served at ..._sr.pdf for 2020-2022:
  - 2020: issues 1..62
  - 2021: issues 1..41
  - 2022: issues 1..38

Polite: one sequential thread, 4-8 s per request (sr/_common.polite_get), honest UA.
Append-only manifest (sr/documents/subotica_manifest.jsonl) for instant resume.

Usage:
    python sr/subotica_latin_download.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _common import fetch_pdf_bytes, save_pdf  # noqa: E402

BASE = "https://subotica.ls.gov.rs/documents/sluzbeni_list"
DOCS_DIR = os.path.join(HERE, "documents")
OUT_DIR = os.path.join(DOCS_DIR, "latin_subotica")
MANIFEST = os.path.join(DOCS_DIR, "subotica_manifest.jsonl")
MAX_PDF_BYTES = 25 * 1024 * 1024

RANGES = [
    (2020, 62),
    (2021, 41),
    (2022, 38),
]

_DIA = set("čćšžđČĆŠŽĐ")
_SR_FW = {"i", "u", "je", "se", "na", "za", "od", "da", "su", "koji", "kao", "ili", "sa", "što", "koje", "biti"}
_EN_FW = {"the", "of", "and", "to", "in", "is", "for", "that", "with", "are"}


def script_stats(data: bytes) -> dict:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(data)
    pages = len(pdf)
    parts = []
    try:
        for i in range(min(pages, 10)):
            page = pdf[i]
            tp = page.get_textpage()
            parts.append(tp.get_text_range() or "")
            tp.close()
            page.close()
    finally:
        pdf.close()
    t = "".join(parts)
    cyr = sum(1 for c in t if "\u0400" <= c <= "\u04ff")
    lat = sum(1 for c in t if ("a" <= c.lower() <= "z") or c in _DIA)
    dia = sum(1 for c in t if c in _DIA)
    ctrl = sum(1 for c in t if (ord(c) < 32 and c not in "\t\r\n\f\v") or 0x7F <= ord(c) <= 0x9F)
    yus = len(re.findall(r"[A-Za-z][|`^~{}\[\]\\@][A-Za-z]", t))
    words = re.findall(r"[a-zčćšžđ]+", t.lower())
    sr_fw = sum(1 for w in words if w in _SR_FW)
    en_fw = sum(1 for w in words if w in _EN_FW)
    if lat + cyr < 500 or ctrl * 20 >= len(t) + 1 or yus >= 5:
        verdict = "bad_text"
    elif cyr * 5 >= lat:
        verdict = "cyrillic" if cyr > lat else "mixed"
    elif dia * 1000 < lat * 8:
        verdict = "no_diacritics"
    elif sr_fw <= 2 * en_fw:
        verdict = "english"
    else:
        verdict = "latin"
    return {
        "pages": pages,
        "lat": lat,
        "cyr": cyr,
        "dia_permille": round(1000 * dia / max(lat, 1), 1),
        "ctrl": ctrl,
        "yus": yus,
        "sr_fw": sr_fw,
        "en_fw": en_fw,
        "verdict": verdict,
    }


def load_state():
    tried, kept = set(), 0
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tried.add(e.get("url"))
                kept += e.get("status") == "kept"
    return tried, kept


def log(entry: dict):
    entry["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(MANIFEST, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tried, kept = load_state()
    urls = [
        (y, n, f"{BASE}/su_sl_{y}_{n}_sr.pdf")
        for y, hi in RANGES
        for n in range(1, hi + 1)
    ]
    todo = [(y, n, u) for y, n, u in urls if u not in tried]
    print(f"subotica_latin_download: total={len(urls)} already_tried={len(tried)} kept={kept} todo={len(todo)}", flush=True)

    counts: dict[str, int] = {}
    for idx, (y, n, url) in enumerate(todo, 1):
        data, err = fetch_pdf_bytes(url, MAX_PDF_BYTES, timeout=120)
        if data is None:
            counts["fetch_err"] = counts.get("fetch_err", 0) + 1
            log({"year": y, "issue": n, "url": url, "status": "fetch_err", "err": err})
            print(f"[{idx}/{len(todo)}] fetch_err {err} su_sl_{y}_{n}_sr.pdf", flush=True)
            continue
        try:
            st = script_stats(data)
        except Exception as exc:  # noqa: BLE001
            counts["parse_err"] = counts.get("parse_err", 0) + 1
            log({"year": y, "issue": n, "url": url, "status": "parse_err", "err": str(exc)[:120]})
            print(f"[{idx}/{len(todo)}] parse_err su_sl_{y}_{n}_sr.pdf: {exc}", flush=True)
            continue
        v = st["verdict"]
        counts[v] = counts.get(v, 0) + 1
        if v == "latin":
            dest = os.path.join(OUT_DIR, f"su_sl_{y}_{n:02d}_sr.pdf")
            save_pdf(data, dest)
            kept += 1
            log({"year": y, "issue": n, "url": url, **st, "status": "kept", "path": dest, "bytes": len(data)})
        else:
            log({"year": y, "issue": n, "url": url, **st, "status": "rejected", "bytes": len(data)})
        print(
            f"[{idx}/{len(todo)}] {v:13s} {st['pages']}p lat={st['lat']} cyr={st['cyr']} "
            f"dia={st['dia_permille']} su_sl_{y}_{n}_sr.pdf | kept={kept}",
            flush=True,
        )

    print(f"DONE subotica_latin_download: kept_total={kept} this_run={counts}", flush=True)


if __name__ == "__main__":
    main()
