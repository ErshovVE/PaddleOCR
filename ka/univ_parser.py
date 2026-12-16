"""University PDF sources for the ka bulk driver: gtu.edu.ge, iliauni.edu.ge, gau.edu.ge.

Findings from ka/ka_news_gov_research.md (2026-12-08) plus live probes (2026-12-08):
text layers confirmed real Georgian Mkhedruli on all three. PDF path patterns:
  gtu      https://www.gtu.edu.ge/uploads/YYYY/MM/<name>.pdf   (sections /dokumentebi/, /bibliotheka/)
  iliauni  https://iliauni.edu.ge/uploads/other/<id>/<id>.pdf  (official acts /ge/samartlebrivi-aqtebi-57,
           news detail pages .page embed PDFs too)
  gau      https://gau.edu.ge/storage/app/media/<path>/<file>.pdf  (/library/services and listings)

Strategy: bounded BFS over internal listing/detail pages per host, collecting
.pdf URLs matching the site's path pattern anywhere in the page HTML (href or
data attributes). Candidates are yielded lazily for the round-robin driver.

Politeness: common.polite_get (sequential, 4-8 s per-host delay, honest UA).
No new packages. Usage:
  python univ_parser.py --probe            # crawl few pages, report PDF counts
  python univ_parser.py --probe --sample 1 # + download/verify 1 PDF per source
"""
import argparse
import os
import re
import sys
from collections import deque
from urllib.parse import urljoin, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import common  # noqa: E402

SOURCES = {
    "gtu": {
        "hosts": {"www.gtu.edu.ge", "gtu.edu.ge"},
        "seeds": [
            "https://www.gtu.edu.ge/dokumentebi/",
            "https://www.gtu.edu.ge/bibliotheka/",
            "https://www.gtu.edu.ge/resursebi/bibliotheka/",
        ],
        "pdf_path": "/uploads/",
    },
    "iliauni": {
        "hosts": {"iliauni.edu.ge", "www.iliauni.edu.ge"},
        "seeds": [
            "https://iliauni.edu.ge/ge/samartlebrivi-aqtebi-57",
            "https://iliauni.edu.ge/ge/siaxleebi-8",
        ],
        "pdf_path": "/uploads/other/",
    },
    "gau": {
        "hosts": {"gau.edu.ge", "www.gau.edu.ge"},
        "seeds": [
            "https://gau.edu.ge/library/services",
            "https://gau.edu.ge/ka/library/services",
        ],
        "pdf_path": "/storage/app/media/",
    },
}

PDF_RE = re.compile(r'["\']([^"\'<>\s]+?\.pdf)(?:[#?][^"\']*)?["\']', re.I)
HREF_RE = re.compile(r'href=(?:"([^"]+)"|\'([^\']+)\')', re.I)
ASSET_EXT = (".css", ".js", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".ico",
             ".woff", ".woff2", ".ttf", ".eot", ".map", ".xml", ".json", ".pdf")
SKIP_LINK_HINTS = ("logout", "login", "calendar/print", "mailto:", "tel:", "javascript:")


def _same_host(url, hosts):
    p = urlparse(url)
    return p.scheme in ("http", "https") and p.netloc.lower() in hosts


def _is_pdf(url, cfg):
    p = urlparse(url)
    return p.path.lower().endswith(".pdf") and cfg["pdf_path"] in p.path


def extract_pdfs(html, base_url, cfg):
    out = []
    for m in PDF_RE.finditer(html):
        url = urljoin(base_url, m.group(1))
        if _same_host(url, cfg["hosts"]) and _is_pdf(url, cfg):
            out.append(url)
    # dedupe preserving order
    seen = set()
    for u in out:
        if u not in seen:
            seen.add(u)
            yield u


def extract_links(html, base_url, cfg):
    for m in HREF_RE.finditer(html):
        href = m.group(1) or m.group(2) or ""
        low = href.lower()
        if not href or href.startswith("#") or any(h in low for h in SKIP_LINK_HINTS):
            continue
        url = urljoin(base_url, href)
        if not _same_host(url, cfg["hosts"]):
            continue
        path = urlparse(url).path.lower()
        if path.endswith(ASSET_EXT):
            continue
        yield url


def crawl(source_key, max_pages=400, max_queue=2000, state=None, on_state=None):
    """Yield PDF URLs found by a bounded BFS over the site's internal pages.

    Optional `state` dict ({visited, queue, seen_pdfs}) resumes BFS without
    re-fetching previously crawled pages; `on_state(state_dict)` persists it.
    """
    cfg = SOURCES[source_key]
    if state:
        visited = set(state.get("visited", []))
        queue = deque(state.get("queue", []))
        seen_pdfs = set(state.get("seen_pdfs", []))
        if not queue and not visited:
            queue = deque(cfg["seeds"])
    else:
        visited = set()
        queue = deque(cfg["seeds"])
        seen_pdfs = set()
    pages = 0
    while queue and pages < max_pages and len(visited) < max_queue:
        url = queue.popleft()
        if url in visited:
            continue
        visited.add(url)
        try:
            resp = common.polite_get(url)
        except Exception as e:  # noqa: BLE001
            print(f"[{source_key}] fetch error {url}: {e!r}", flush=True)
            continue
        pages += 1
        if resp.status_code != 200:
            if on_state is not None:
                on_state({
                    "visited": list(visited),
                    "queue": list(queue),
                    "seen_pdfs": list(seen_pdfs),
                })
            continue
        html = resp.text
        for link in extract_links(html, resp.url, cfg):
            if link not in visited and link not in queue:
                queue.append(link)
        new_pdfs = []
        for pdf_url in extract_pdfs(html, resp.url, cfg):
            if pdf_url not in seen_pdfs:
                seen_pdfs.add(pdf_url)
                new_pdfs.append(pdf_url)
        if on_state is not None:
            on_state({
                "visited": list(visited),
                "queue": list(queue),
                "seen_pdfs": list(seen_pdfs),
            })
        for pdf_url in new_pdfs:
            yield pdf_url
    print(f"[{source_key}] crawl done: pages={pages} visited={len(visited)} "
          f"pdfs={len(seen_pdfs)}", flush=True)


def probe(source_key, max_pages=10, samples=0):
    cfg = SOURCES[source_key]
    gen = crawl(source_key, max_pages=max_pages)
    pdfs = []
    for u in gen:
        pdfs.append(u)
        if samples and len(pdfs) >= max(samples * 4, 8):
            break  # stop crawling early once we have enough to sample
    print(f"[{source_key}] probe: {len(pdfs)} PDF urls found")
    results = []
    if samples:
        from bulk_download import verify_text_layer  # lazy: avoids import cycle
        from dspace_source import download_pdf
        dest = os.path.join(HERE, "samples", source_key)
        for u in pdfs[:samples]:
            try:
                dl = download_pdf(u, dest, source_key)
            except Exception as e:  # noqa: BLE001
                print(f"  download error {u}: {e!r}")
                continue
            if not dl["ok"]:
                print(f"  download failed {u}: {dl.get('error')}")
                continue
            check = verify_text_layer(dl["path"])
            print(f"  {u} -> {dl['bytes']} bytes, layer ok={check['ok']} "
                  f"ka={check['georgian_chars']} total={check['total_chars']}")
            results.append({"url": u, "bytes": dl["bytes"], "layer": check})
    return {"source": source_key, "pdf_urls": len(pdfs), "samples": results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--max-pages", type=int, default=10)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--source", default=None, help="one of gtu/iliauni/gau (default: all)")
    args = ap.parse_args()
    keys = [args.source] if args.source else sorted(SOURCES)
    out = {}
    for k in keys:
        out[k] = probe(k, max_pages=args.max_pages, samples=args.sample)
    print("\nSUMMARY:", {k: v["pdf_urls"] for k, v in out.items()})


if __name__ == "__main__":
    main()