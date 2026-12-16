# C:\Users\pirat\Documents\GitHub\PaddleOCR\ka\bulk_download.py (project room)
"""Bulk driver: download ~500 verified Georgian-Unicode PDFs.

Sources (round-robin, retry via the circle):
  matsne      - Legislative Herald search, paginated; direct download URLs.
  tsu         - Tbilisi State University DSpace (OAI-PMH).
  openscience - OpenScience.ge DSpace-CRIS (OAI-PMH).
  nplg        - National Parliamentary Library DSpace (OAI-PMH, 20 MB cap).
  gtu         - Georgian Technical University (univ_parser BFS; uploads/YYYY/MM).
  iliauni     - Ilia State University web site (univ_parser BFS; uploads/other/).
  gau         - Georgian Agricultural University (univ_parser BFS; storage/app/media/).
  (iliauni EPrints OAI and geostat excluded: Latin-transliterated text layers, 0 Georgian Unicode.)

Rules (owner): sequential requests with 4-8 s per-host delays (common.polite_get),
no new packages, text-layer filter via verify_text_layer (Georgian chars),
manifest ka/documents/manifest.jsonl (append-only, resume by URL), no git commits
of downloaded data (ka/documents/ is gitignored).

Usage: python bulk_download.py [--target 500] [--limit-per-source N]
"""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import polite_get  # noqa: E402
from dspace_source import SITES, download_pdf, find_pdf_in_page, record_landing_urls  # noqa: E402
from oai import list_records  # noqa: E402
import matsne_parser  # noqa: E402
import univ_parser  # noqa: E402


def verify_text_layer(pdf_path, min_chars=200, min_georgian_chars=50):
    """Local replacement for common.verify_text_layer: pypdfium2 instead of
    pypdf (pypdf is not installed anywhere on this machine; pypdfium2 is, in
    the doc-generator venv the owner approved for sr). Same contract."""
    import pypdfium2 as pdfium
    doc = None
    try:
        doc = pdfium.PdfDocument(pdf_path)
        parts = []
        for i in range(min(len(doc), 20)):
            page = doc[i]
            tp = page.get_textpage()
            parts.append(tp.get_text_range() or "")
            tp.close()
            page.close()
        text = "\n".join(parts)
        georgian = sum(
            1 for ch in text if ("\u10d0" <= ch <= "\u10f0") or ("\u1c90" <= ch <= "\u1cbf")
        )
        ok = len(text) >= min_chars and georgian >= min_georgian_chars
        sample = " ".join(text.split())[:300]
        return {"ok": ok, "total_chars": len(text), "georgian_chars": georgian, "sample": sample}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "total_chars": 0, "georgian_chars": 0, "sample": "", "error": str(e)}
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:  # noqa: BLE001
                pass

DOCS_DIR = os.path.join(HERE, "documents")
MANIFEST = os.path.join(DOCS_DIR, "manifest.jsonl")
CURSORS_PATH = os.path.join(DOCS_DIR, "cursors.json")
MAX_PDF_BYTES = 25 * 1024 * 1024

MATSNE_BASE = "https://www.matsne.gov.ge"

_state_lock = threading.Lock()
_pdfium_lock = threading.Lock()


def load_cursors():
    if os.path.exists(CURSORS_PATH):
        try:
            with open(CURSORS_PATH, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            pass
    return {"matsne_page": 1, "oai_tokens": {}, "seen_oai_ids": {}, "univ_state": {}}


def save_cursors(cursors, mutator=None):
    with _state_lock:
        if mutator is not None:
            mutator(cursors)
        os.makedirs(DOCS_DIR, exist_ok=True)
        tmp = f"{CURSORS_PATH}.{threading.get_ident()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cursors, f, ensure_ascii=False)
        os.replace(tmp, CURSORS_PATH)


def log(entry):
    entry["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with _state_lock:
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


def matsne_candidates(cursors):
    """Yield (source, pdf_url) from paginated Matsne search, resuming from saved page."""
    seen = set()
    page = max(1, int(cursors.get("matsne_page", 1)))
    while True:
        url = matsne_parser.SEARCH_URL + (f"&page={page}" if page > 1 else "")
        try:
            resp = polite_get(url)
        except Exception as e:  # noqa: BLE001
            print(f"matsne page {page}: {e!r}", flush=True)
            return
        if resp.status_code != 200:
            print(f"matsne page {page}: HTTP {resp.status_code}", flush=True)
            return
        ids = [(d, p or "0") for d, p in matsne_parser.VIEW_RE.findall(resp.text)]
        pairs = []
        for d, p in ids:
            if (d, p) not in seen:
                seen.add((d, p))
                pairs.append((d, p))
        if not pairs:
            return
        for d, p in pairs:
            yield ("matsne", f"{MATSNE_BASE}/ka/document/download/{d}/{p}/ge/pdf")
        page += 1
        save_cursors(cursors, lambda c, p=page: c.__setitem__("matsne_page", p))
        if page > 200:  # safety stop
            return


def dspace_candidates(site_key, cursors, tried_urls):
    """Yield (source, pdf_url) by harvesting OAI records and resolving landings.

    Resumes from saved OAI resumptionToken and skips already-seen OAI record IDs
    (plus handles already present in manifest tried_urls) without re-fetching landings.
    """
    cfg = SITES[site_key]
    with _state_lock:
        seen_ids = set(cursors.setdefault("seen_oai_ids", {}).get(site_key, []))
        start_tok = cursors.get("oai_tokens", {}).get(site_key)
    # Extract handle substrings (e.g. "1234/141873" or "123456789/1234") from already-tried URLs
    tried_handles = set()
    for u in tried_urls:
        m = re.search(r"/(?:bitstream|handle)/([^/]+/\d+)", u)
        if m:
            tried_handles.add(m.group(1))

    def _on_token(tok):
        save_cursors(cursors, lambda c: c.setdefault("oai_tokens", {}).__setitem__(site_key, tok))

    try:
        rec_iter = list_records(
            cfg["oai"],
            metadata_prefix=cfg["prefix"],
            max_records=10000,
            set_name=cfg.get("set"),
            start_token=start_tok,
            on_token=_on_token,
        )
        for rec in rec_iter:
            rec_id = rec.get("identifier") or ""
            if rec_id and rec_id in seen_ids:
                continue
            landings = record_landing_urls(rec)
            if not landings:
                if rec_id:
                    seen_ids.add(rec_id)
                continue
            # Fast skip if handle is already in manifest tried_urls (zero network calls!)
            if any(
                (m := re.search(r"/handle/([^/]+/\d+)", u)) and m.group(1) in tried_handles
                for u in landings
            ):
                if rec_id:
                    seen_ids.add(rec_id)
                continue
            pdf_url = None
            for u in landings[:2]:
                if u.lower().endswith(".pdf"):
                    pdf_url = u
                    break
                try:
                    page = polite_get(u)
                    if page.status_code == 200:
                        pdf_url = find_pdf_in_page(page.text, page.url)
                        if pdf_url:
                            break
                except Exception:  # noqa: BLE001
                    continue
            if rec_id:
                seen_ids.add(rec_id)
                snap = list(seen_ids)
                save_cursors(cursors, lambda c, s=snap: c.setdefault("seen_oai_ids", {}).__setitem__(site_key, s))
            if pdf_url:
                yield (site_key, pdf_url)
    except Exception as e:  # noqa: BLE001
        print(f"{site_key}: OAI error {e!r}", flush=True)
        return


def univ_candidates(source_key, cursors):
    """Wrap univ_parser.crawl into the driver's (source, pdf_url) contract with BFS resume."""
    def _on_state(st):
        save_cursors(cursors, lambda c: c.setdefault("univ_state", {}).__setitem__(source_key, st))

    with _state_lock:
        state = cursors.get("univ_state", {}).get(source_key)
    for url in univ_parser.crawl(source_key, max_pages=1000, state=state, on_state=_on_state):
        yield (source_key, url)


def existing_sha256():
    seen = set()
    if os.path.isdir(DOCS_DIR):
        for top, _, files in os.walk(DOCS_DIR):
            for fn in files:
                if fn.lower().endswith(".pdf"):
                    try:
                        with open(os.path.join(top, fn), "rb") as f:
                            seen.add(hashlib.sha256(f.read()).hexdigest())
                    except OSError:
                        pass
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=500)
    ap.add_argument("--limit-per-source", type=int, default=0,
                    help="optional cap of kept docs per source (0 = no cap)")
    args = ap.parse_args()

    tried, kept = load_manifest()
    cursors = load_cursors()
    seen_hashes = existing_sha256()
    sources = {
        "matsne": matsne_candidates(cursors),
        "tsu": dspace_candidates("tsu", cursors, tried),
        "openscience": dspace_candidates("openscience", cursors, tried),
        "nplg": dspace_candidates("nplg", cursors, tried),
        "gtu": univ_candidates("gtu", cursors),
        "iliauni": univ_candidates("iliauni", cursors),
        "gau": univ_candidates("gau", cursors),
    }
    total_kept = [sum(kept.values())]
    stop_event = threading.Event()
    print(f"start: target={args.target} already_kept={kept} total={total_kept[0]} (7 per-host threads)", flush=True)

    def _worker(name, gen):
        while not stop_event.is_set():
            with _state_lock:
                if total_kept[0] >= args.target:
                    stop_event.set()
                    break
                if args.limit_per_source and kept.get(name, 0) >= args.limit_per_source:
                    break
            try:
                cand = next(gen)
            except StopIteration:
                print(f"[{name}] exhausted", flush=True)
                break
            except Exception as e:  # noqa: BLE001
                print(f"[{name}] candidate error {e!r}", flush=True)
                break
            source, url = cand
            with _state_lock:
                if total_kept[0] >= args.target:
                    stop_event.set()
                    break
                if url in tried:
                    continue
                tried.add(url)
            dest = os.path.join(DOCS_DIR, source)
            try:
                dl = download_pdf(url, dest, source, max_bytes=MAX_PDF_BYTES)
            except Exception as e:  # noqa: BLE001
                log({"source": source, "url": url, "status": "failed", "error": repr(e)})
                continue
            if not dl["ok"]:
                log({"source": source, "url": url, "status": "failed", "error": dl.get("error")})
                continue
            with open(dl["path"], "rb") as fh:
                digest = hashlib.sha256(fh.read()).hexdigest()
            with _state_lock:
                is_dup = digest in seen_hashes
            if is_dup:
                os.remove(dl["path"])
                log({"source": source, "url": url, "status": "duplicate", "sha256": digest})
                continue
            with _pdfium_lock:
                check = verify_text_layer(dl["path"])
            if check["ok"]:
                with _state_lock:
                    if digest in seen_hashes:
                        os.remove(dl["path"])
                        log({"source": source, "url": url, "status": "duplicate", "sha256": digest})
                        continue
                    seen_hashes.add(digest)
                    total_kept[0] += 1
                    kept[source] = kept.get(source, 0) + 1
                    cur_total = total_kept[0]
                    if cur_total >= args.target:
                        stop_event.set()
                log({"source": source, "url": url, "status": "kept", "path": dl["path"],
                     "bytes": dl["bytes"], "sha256": digest, "total_chars": check["total_chars"],
                     "georgian_chars": check["georgian_chars"], "sample": check["sample"][:120]})
                if cur_total % 10 == 0:
                    with _state_lock:
                        print(f"progress: kept_total={total_kept[0]}/{args.target} kept={dict(kept)}", flush=True)
            else:
                os.remove(dl["path"])
                log({"source": source, "url": url, "status": "rejected",
                     "total_chars": check["total_chars"],
                     "georgian_chars": check["georgian_chars"]})

    threads = [
        threading.Thread(target=_worker, args=(name, gen), name=f"dl-{name}", daemon=True)
        for name, gen in sources.items()
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    print(f"DONE: target={args.target} kept_total={total_kept[0]} kept={kept}", flush=True)


if __name__ == "__main__":
    main()