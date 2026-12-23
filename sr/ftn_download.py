"""Download Serbian-Latin text-layer PDFs from Zbornik radova FTN Novi Sad (OJS).

Source: https://zbornik.ftn.uns.ac.rs (OJS 3.4). Article list via OAI-PMH oai_dc;
dc:relation .../article/view/{A}/{G} gives the PDF galley at .../article/download/{A}/{G}.

Polite: one sequential thread, 4-8 s per request (sr/_common.polite_get), honest UA.
Append-only manifest (sr/documents/ftn_manifest.jsonl) + OAI resumption token
(sr/documents/ftn_cursor.json) for resume. Only Serbian-Latin PDFs are saved
(sr/documents/latin_ftn/); the rest are logged with their counts.

Usage:
    python sr/ftn_download.py [--limit 100] [--target 0]
      --limit   max PDFs to download in this run (0 = no limit)
      --target  stop after this many kept PDFs in total (0 = no limit)
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _common import fetch_pdf_bytes, polite_get, save_pdf  # noqa: E402

BASE = "https://zbornik.ftn.uns.ac.rs/index.php/zbornik"
OAI = f"{BASE}/oai"
DOCS_DIR = os.path.join(HERE, "documents")
OUT_DIR = os.path.join(DOCS_DIR, "latin_ftn")
MANIFEST = os.path.join(DOCS_DIR, "ftn_manifest.jsonl")
CURSOR = os.path.join(DOCS_DIR, "ftn_cursor.json")
MAX_PDF_BYTES = 25 * 1024 * 1024

_DIA = set("čćšžđČĆŠŽĐ")
_SR_FW = {"i", "u", "je", "se", "na", "za", "od", "da", "su", "koji", "kao", "ili", "sa", "što", "koje", "biti"}
_EN_FW = {"the", "of", "and", "to", "in", "is", "for", "that", "with", "are"}


def script_stats(data: bytes) -> dict:
    """Text-layer stats of the first 10 pages and the Serbian-Latin verdict."""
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
    return {"pages": pages, "lat": lat, "cyr": cyr, "dia_permille": round(1000 * dia / max(lat, 1), 1),
            "ctrl": ctrl, "yus": yus, "sr_fw": sr_fw, "en_fw": en_fw, "verdict": verdict}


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
    token = None
    if os.path.exists(CURSOR):
        try:
            token = json.load(open(CURSOR, encoding="utf-8")).get("token")
        except (OSError, json.JSONDecodeError):
            token = None
    return tried, kept, token


def save_token(token):
    tmp = CURSOR + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"token": token, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
    os.replace(tmp, CURSOR)


def log(entry):
    entry["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(MANIFEST, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def oai_page(token):
    """Returns (records, next_token) or None if the token is stale/expired."""
    url = (f"{OAI}?verb=ListRecords&resumptionToken={token}" if token
           else f"{OAI}?verb=ListRecords&metadataPrefix=oai_dc")
    r = polite_get(url, timeout=60)
    if r is None or r.status_code != 200:
        raise RuntimeError(f"OAI request failed: {None if r is None else r.status_code}")
    x = r.text
    if 'code="badResumptionToken"' in x:
        return None
    recs = []
    for rec in re.findall(r"<record>.*?</record>", x, re.S):
        oai_id = re.search(r"<identifier>(.*?)</identifier>", rec)
        langs = [s.strip() for s in re.findall(r"<dc:language>(.*?)</dc:language>", rec)]
        for rel in re.findall(r"<dc:relation>(.*?)</dc:relation>", rec):
            m = re.search(r"article/view/(\d+)/(\d+)", html.unescape(rel))
            if m:
                recs.append({"oai_id": oai_id.group(1) if oai_id else None, "lang": langs,
                             "url": f"{BASE}/article/download/{m.group(1)}/{m.group(2)}",
                             "article": int(m.group(1))})
    m = re.search(r"<resumptionToken[^>]*>([^<]*)</resumptionToken>", x)
    return recs, (m.group(1).strip() if m and m.group(1).strip() else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--target", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    tried, kept, token = load_state()
    print(f"ftn_download: already tried={len(tried)} kept={kept}, limit={args.limit}", flush=True)

    done = 0
    counts: dict[str, int] = {}
    while True:
        page = oai_page(token)
        if page is None:
            print("resumption token expired - restarting the OAI list (tried URLs are skipped)", flush=True)
            token = None
            page = oai_page(None)
        recs, next_token = page
        for rec in recs:
            if rec["url"] in tried:
                continue
            if (args.limit and done >= args.limit) or (args.target and kept >= args.target):
                print(f"STOP: downloaded={done} kept_total={kept} this_run={counts}", flush=True)
                return
            tried.add(rec["url"])
            data, err = fetch_pdf_bytes(rec["url"], MAX_PDF_BYTES, timeout=120)
            done += 1
            if data is None:
                counts["fetch_err"] = counts.get("fetch_err", 0) + 1
                log({**rec, "status": "fetch_err", "err": err})
                continue
            try:
                st = script_stats(data)
            except Exception as exc:  # noqa: BLE001 - log any parse failure and go on
                counts["parse_err"] = counts.get("parse_err", 0) + 1
                log({**rec, "status": "parse_err", "err": str(exc)[:120]})
                continue
            v = st["verdict"]
            counts[v] = counts.get(v, 0) + 1
            if v == "latin":
                h = hashlib.sha1(rec["url"].encode()).hexdigest()[:8]
                dest = os.path.join(OUT_DIR, f"ftn_{rec['article']}_{h}.pdf")
                save_pdf(data, dest)
                kept += 1
                log({**rec, **st, "status": "kept", "path": dest, "bytes": len(data)})
            else:
                log({**rec, **st, "status": "rejected", "bytes": len(data)})
            print(f"[{done}] {v:13s} {st['pages']}p lat={st['lat']} cyr={st['cyr']} "
                  f"dia={st['dia_permille']} {rec['url'].rsplit('/', 2)[-2]} | kept={kept}", flush=True)
        if not next_token:
            print(f"END of OAI list: downloaded={done} kept_total={kept} this_run={counts}", flush=True)
            save_token(None)
            return
        token = next_token
        save_token(token)


if __name__ == "__main__":
    main()
