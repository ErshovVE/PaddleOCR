# C:\Users\pirat\Documents\GitHub\PaddleOCR\sr\bulk_download.py (project room)
"""Bulk driver: download ~500 verified Serbian-Cyrillic text-layer PDFs.

Sources (round-robin, retry via the circle):
  parlament - Narodna skupstina landing PDF links (/upload/archive/files/cir/pdf/...).
  novisad   - Sluzbeni list Novog Sada, per-year pages (Sl-NN issues), years 2017-2025.
  tehnis    - teknis.privreda.gov.rs /dokumenti.html (~160 PDFs).
  dri       - dri.rs /konacni-izvestaji-o-reviziji (+ ?page=N while new links appear).
  (sllistbeograd excluded: subset-font garbage layers; doiserbia: scans without layer.)

Rules (owner): sequential requests, 4-8 s per-host delays (_common.polite_get),
no new packages, text-layer filter via pdf_text_report (pypdfium2, doc-generator venv),
manifest sr/documents/manifest.jsonl (append-only, resume by URL), no git commits
of downloaded data (sr/documents/ is gitignored).

Run with: C:\\Users\\pirat\\Documents\\GitHub\\doc-generator\\.venv\\Scripts\\python.exe bulk_download.py
"""
import argparse
import html as html_mod
import json
import os
import re
import sys
import time
from urllib.parse import urljoin, quote

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from _common import fetch_pdf_bytes, polite_get, pdf_text_report, save_pdf  # noqa: E402

DOCS_DIR = os.path.join(HERE, "documents")
MANIFEST = os.path.join(DOCS_DIR, "manifest.jsonl")
MAX_PDF_BYTES = 30 * 1024 * 1024


def log(entry):
    entry["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    os.makedirs(DOCS_DIR, exist_ok=True)
    with open(MANIFEST, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(json.dumps(entry, ensure_ascii=True), flush=True)


def load_manifest():
    tried, kept = set(), {}
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if e.get("url"):
                    tried.add(e["url"])
                if e.get("status") == "kept":
                    kept[e.get("source")] = kept.get(e.get("source"), 0) + 1
    return tried, kept


def pdf_hrefs(html, base_url, only=None):
    out = []
    for m in re.finditer(r'href="([^"]*\.pdf[^"]*)"', html, re.I):
        href = urljoin(base_url, html_mod.unescape(m.group(1)).split("#")[0])
        if only and not only(href):
            continue
        if href not in out:
            out.append(href)
    return out


def parlament_candidates():
    BASE = "https://www.parlament.gov.rs"
    r = polite_get(BASE + "/", timeout=60)
    if r is None or r.status_code != 200:
        print("parlament: landing failed", flush=True)
        return
    for u in pdf_hrefs(r.text, BASE):
        yield ("parlament", u)


def novisad_candidates():
    BASE = "https://skupstina.novisad.rs"
    for year in range(2025, 2016, -1):
        r = polite_get(f"{BASE}/sluzbeni-listovi-{year}/", timeout=60)
        if r is None or r.status_code != 200:
            print(f"novisad {year}: page failed", flush=True)
            continue
        for u in pdf_hrefs(r.text, r.url, only=lambda h: re.search(r"Sl-\d+", h)):
            yield ("novisad", u)


def tehnis_candidates():
    BASE = "http://tehnis.privreda.gov.rs"
    r = polite_get(f"{BASE}/dokumenti.html", timeout=60)
    if r is None or r.status_code != 200:
        print("tehnis: documents page failed", flush=True)
        return
    pdfs = pdf_hrefs(r.text, r.url)
    preferred = [p for p in pdfs if re.search(r"(Zakon|Uredba|Pravilnik)", p, re.I)]
    for u in preferred + [p for p in pdfs if p not in preferred]:
        yield ("tehnis", u)


def dri_candidates():
    BASE = "https://www.dri.rs"
    seen = set()
    page = 1
    while page <= 50:
        url = f"{BASE}/konacni-izvestaji-o-reviziji" + (f"?page={page}" if page > 1 else "")
        r = polite_get(url, timeout=60)
        if r is None or r.status_code != 200:
            print(f"dri page {page}: failed", flush=True)
            return
        new = [u for u in pdf_hrefs(r.text, r.url, only=lambda h: "/storage/" in h) if u not in seen]
        if not new:
            return
        seen.update(new)
        for u in new:
            yield ("dri", u)
        page += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=500)
    ap.add_argument("--limit-per-source", type=int, default=0)
    args = ap.parse_args()

    tried, kept = load_manifest()
    sources = {
        "parlament": parlament_candidates(),
        "novisad": novisad_candidates(),
        "tehnis": tehnis_candidates(),
        "dri": dri_candidates(),
    }
    total_kept = sum(kept.values())
    print(f"start: target={args.target} already_kept={kept} total={total_kept}", flush=True)

    cycle = 0
    while total_kept < args.target and sources:
        cycle += 1
        exhausted = []
        for name, gen in list(sources.items()):
            if total_kept >= args.target:
                break
            if args.limit_per_source and kept.get(name, 0) >= args.limit_per_source:
                exhausted.append(name)
                continue
            try:
                cand = next(gen)
            except StopIteration:
                exhausted.append(name)
                continue
            except Exception as e:  # noqa: BLE001
                print(f"{name}: candidate error {e!r}", flush=True)
                exhausted.append(name)
                continue
            source, url = cand
            if url in tried:
                continue
            tried.add(url)
            data, err = fetch_pdf_bytes(quote(url, safe=":/?&=%()+,;'@~"), MAX_PDF_BYTES, timeout=180)
            if data is None:
                log({"source": source, "url": url, "status": "failed", "error": err})
                continue
            rep = pdf_text_report(data)
            cyr, lat = rep["cyrillic_chars"], rep["latin_chars"]
            is_cyr = rep["quality"] == "clean" and rep["text_chars"] > 100 and cyr >= 50
            is_lat = rep["quality"] == "clean" and rep["text_chars"] > 100 and lat > cyr * 3 and lat >= 50
            if is_cyr or is_lat:
                dest = os.path.join(DOCS_DIR, source if is_cyr else "latin")
                name = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(url.split("?")[0])) or "doc.pdf"
                if not name.lower().endswith(".pdf"):
                    name += ".pdf"
                path = os.path.join(dest, name)
                i = 1
                while os.path.exists(path):
                    path = os.path.join(dest, name[:-4] + f"_{i}.pdf")
                    i += 1
                save_pdf(data, path)
                total_kept += 1
                kept[source] = kept.get(source, 0) + 1
                log({"source": source, "url": url, "status": "kept", "script": "cyr" if is_cyr else "lat",
                     "path": path, "bytes": len(data), "pages": rep["pages"],
                     "text_chars": rep["text_chars"], "cyrillic_chars": cyr, "latin_chars": lat,
                     "sample": rep["sample_text"][:120]})
            else:
                log({"source": source, "url": url, "status": "rejected",
                     "quality": rep["quality"], "text_chars": rep["text_chars"],
                     "cyrillic_chars": cyr, "latin_chars": lat})
        for name in exhausted:
            sources.pop(name, None)
        print(f"cycle {cycle}: kept_total={total_kept} kept={kept} active={list(sources)}", flush=True)
        if not sources:
            break

    print(f"DONE: target={args.target} kept_total={total_kept} kept={kept}", flush=True)


if __name__ == "__main__":
    main()