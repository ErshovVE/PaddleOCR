"""Geostat (Georgian National Statistics Office, https://www.geostat.ge) PDF parser.

Findings from probing (2026-12-08):
- The site is largely server-rendered; publication listings live under
  /ka/single-categories/{id} pages. Each item links to /ka/single-archive/{id}
  (file) or deeper /ka/single-categories/{id} (folder).
- A single-archive page embeds the actual file in
  <div class='archive-file-inside'><a href="https://geostat.ge/media/{nid}/{name}">
  The file may be a direct .pdf or a .zip ("დატვირთვა" = download).
- No XHR/JSON API needed: plain requests + regex on stdlib is enough.

Politeness: sequential requests, 4-8 s per-host delay via common.polite_get,
honest UA, max file size cap, no parallel downloads.
"""
import argparse
import json
import os
import re
import sys
import time
from urllib.parse import urljoin

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

BASE = "https://www.geostat.ge"
SEEDS = [
    f"{BASE}/ka/single-categories/121",   # კვარტალური (quarterly)
    f"{BASE}/ka/single-categories/122",   # წლიური (annual)
]
MAX_FILE_BYTES = 20 * 1024 * 1024  # 20 MB cap per file
UA_ACCEPT_PDF = "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8"

ITEM_RE = re.compile(
    r"href='(?P<href>[^']*(?:single-archive|single-categories)/\d+[^']*)'", re.I)
FILE_RE = re.compile(
    r"archive-file-inside.*?<a\s+href=\"(?P<href>[^\"]+)\"", re.S | re.I)
TITLE_RE = re.compile(r"<title>(.*?)</title>", re.S)


def strip_tags(html):
    txt = re.sub(r"<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", txt).strip()


def fetch(url):
    r = common.polite_get(url, headers_extra={"Accept": UA_ACCEPT_PDF})
    if r.status_code != 200:
        print(f"  ! HTTP {r.status_code} for {url}")
        return None
    return r.text


def list_items(page_html):
    """Yield (kind, url, label) for archive items on a listing page."""
    seen = set()
    for m in ITEM_RE.finditer(page_html):
        href = m.group("href")
        url = urljoin(BASE, href)
        if url in seen:
            continue
        seen.add(url)
        kind = "file" if "single-archive" in url else "folder"
        yield kind, url


def file_links(page_html):
    out = []
    for m in FILE_RE.finditer(page_html):
        url = urljoin(BASE, m.group("href"))
        if url not in out:
            out.append(url)
    return out


def download(url, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    name = os.path.basename(url.split("?")[0]) or "download"
    dest = os.path.join(dest_dir, name)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"  = already present: {name}")
        return dest, True
    r = common.polite_get(url, headers_extra={"Accept": "*/*"}, stream=True)
    try:
        if r.status_code != 200:
            print(f"  ! HTTP {r.status_code} for {url}")
            return None, False
        size = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                size += len(chunk)
                if size > MAX_FILE_BYTES:
                    f.close()
                    os.remove(dest)
                    print(f"  ! too large (>20MB): {url}")
                    return None, False
                f.write(chunk)
        ctype = r.headers.get("Content-Type", "")
    finally:
        r.close()
    print(f"  + {name} ({size} bytes, {ctype})")
    return dest, True


def crawl_seed(seed, max_files, visited_pages, depth=0, max_depth=3):
    """Crawl a listing page; return list of (pdf_url, title) found."""
    found = []
    html = fetch(seed)
    if html is None:
        return found
    visited_pages.add(seed)
    t = TITLE_RE.search(html)
    page_title = strip_tags(t.group(1)) if t else seed
    print(f"[seed] {page_title[:80]}")
    for kind, url in list_items(html):
        if len(found) >= max_files:
            break
        if url in visited_pages:
            continue
        if kind == "folder":
            if depth < max_depth:
                found.extend(crawl_seed(url, max_files - len(found),
                                        visited_pages, depth + 1, max_depth))
        else:  # file detail page
            time.sleep(1.0)
            fhtml = fetch(url)
            if fhtml is None:
                continue
            visited_pages.add(url)
            ft = TITLE_RE.search(fhtml)
            ftitle = strip_tags(ft.group(1)) if ft else url
            for furl in file_links(fhtml):
                if furl.lower().endswith(".pdf"):
                    found.append((furl, ftitle))
                    print(f"  [pdf] {ftitle[:70]} -> {furl}")
                elif furl.lower().endswith(".zip"):
                    print(f"  [zip, skip] {ftitle[:70]} -> {furl}")
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-files", type=int, default=5)
    args = ap.parse_args()

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "samples", "geostat")
    results_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "results", "geostat.json")

    visited_pages = set()
    candidates = []
    for seed in SEEDS:
        if len(candidates) >= args.max_files:
            break
        candidates.extend(crawl_seed(seed, args.max_files - len(candidates),
                                     visited_pages))

    downloaded = []
    for url, title in candidates[:args.max_files]:
        path, ok = download(url, out_dir)
        if not ok:
            continue
        layer = common.verify_text_layer(path)
        downloaded.append({"url": url, "title": title, "path": path,
                           "layer": layer})
        print(f"  layer: georgian={layer['georgian_chars']} "
              f"total={layer['total_chars']} ok={layer['ok']}")
        time.sleep(2.0)

    result = {
        "source": "geostat.ge",
        "parser": "ka/geostat_parser.py",
        "downloaded": downloaded,
        "pdf_candidates": len(candidates),
        "pages_visited": len(visited_pages),
    }
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(f"\nDone: {len(downloaded)} PDFs, results -> {results_path}")


if __name__ == "__main__":
    main()