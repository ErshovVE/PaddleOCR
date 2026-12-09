"""Generic DSpace / EPrints OAI-PMH source runner.

For each configured site: detect metadata formats, list records via OAI-PMH,
resolve a landing page per record, find a PDF link, download up to N samples,
verify the embedded text layer (Georgian chars present). Polite: sequential,
4-8 s delays per host (via common.polite_get), one record page fetch per PDF tried.

Usage: python dspace_source.py <site_key> [--max-records N] [--samples N]
"""
import argparse
import json
import os
import re
import sys

import requests

from common import polite_get, verify_text_layer
from oai import detect_prefix, list_records

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(HERE, "samples")
RESULTS_DIR = os.path.join(HERE, "results")

SITES = {
    "openscience": {
        "name": "OpenScience.ge (DSpace-CRIS, science papers/dissertations)",
        "oai": "https://openscience.ge/server/oai/request",
        "prefix": "oai_dc",
    },
    "nplg": {
        "name": "Iverieli / National Parliamentary Library of Georgia (dspace.nplg.gov.ge)",
        "oai": "https://dspace.nplg.gov.ge/oai/request",
        "prefix": "oai_dc",
        "set": "com_1234_131461",
        "max_mb": 20,
    },
    "iliauni": {
        "name": "Ilia State University EPrints (eprints.iliauni.edu.ge)",
        "oai": "http://eprints.iliauni.edu.ge/cgi/oai2",
        "prefix": "oai_dc",
    },
    "tsu": {
        "name": "Tbilisi State University DSpace (dspace.tsu.ge)",
        "oai": "https://dspace.tsu.ge/server/oai/request",
        "prefix": "oai_dc",
    },
}

PDF_HREF_RE = re.compile(r'href="([^"]+)"', re.I)
MAX_PDF_BYTES = 40 * 1024 * 1024


def find_pdf_in_page(html, base_url):
    """Return first plausible PDF URL found in an HTML page."""
    for m in PDF_HREF_RE.finditer(html):
        href = m.group(1)
        low = href.lower()
        if low.endswith(".pdf") or "/bitstream/" in low or "citation_pdf_url" in low:
            if href.startswith("http"):
                return href
            from urllib.parse import urljoin
            return urljoin(base_url, href)
    # meta citation_pdf_url
    m = re.search(r'<meta[^>]+citation_pdf_url[^>]+content="([^"]+)"', html, re.I)
    if m:
        return m.group(1)
    return None


def record_landing_urls(rec):
    urls = []
    for v in rec["fields"].get("identifier", []):
        if v.startswith("http"):
            urls.append(v)
    if rec.get("identifier", "").startswith("http"):
        urls.insert(0, rec["identifier"])
    return urls


def download_pdf(url, dest_dir, site_key, max_bytes=MAX_PDF_BYTES):
    """Stream-download a PDF with a hard size cap; abort (and close) if it exceeds max_bytes."""
    os.makedirs(dest_dir, exist_ok=True)
    resp = polite_get(url, stream=True)
    if resp.status_code != 200:
        resp.close()
        return {"url": url, "ok": False, "error": f"HTTP {resp.status_code}"}
    ctype = resp.headers.get("Content-Type", "")
    chunks = []
    total = 0
    first = True
    try:
        for chunk in resp.iter_content(chunk_size=256 * 1024):
            if first:
                first = False
                if not chunk.startswith(b"%PDF"):
                    resp.close()
                    return {"url": url, "ok": False, "error": f"not a PDF (Content-Type={ctype}, first bytes={chunk[:8]!r})"}
                chunks.append(chunk)
                total += len(chunk)
                continue
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                resp.close()
                return {"url": url, "ok": False, "error": f"exceeds size cap ({max_bytes} bytes), skipped"}
    finally:
        resp.close()
    data = b"".join(chunks)
    fname = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(url.split("?")[0]) or "doc.pdf")
    if not fname.lower().endswith(".pdf"):
        fname += ".pdf"
    path = os.path.join(dest_dir, fname)
    i = 1
    while os.path.exists(path):
        path = os.path.join(dest_dir, fname[:-4] + f"_{i}.pdf")
        i += 1
    with open(path, "wb") as f:
        f.write(data)
    return {"url": url, "ok": True, "path": path, "bytes": len(data)}


def run_site(site_key, max_records=30, samples_wanted=3, set_name=None):
    cfg = SITES[site_key]
    if set_name is None:
        set_name = cfg.get("set")
    dest = os.path.join(SAMPLES_DIR, site_key)
    result = {
        "site": cfg["name"], "oai_base": cfg["oai"], "records_enumerated": 0,
        "pdfs_downloaded": 0, "text_layer_verified": 0, "samples": [], "errors": [],
    }
    try:
        info = detect_prefix(cfg["oai"])
        result["metadata_formats"] = info["formats"]
    except Exception as e:  # noqa: BLE001
        result["errors"].append(f"Identify/ListMetadataFormats failed: {e!r}")
        info = {"formats": []}

    prefixes = [cfg["prefix"]]
    for f in info.get("formats", []):
        if f and f not in prefixes and f.startswith("oai"):
            prefixes.append(f)

    rec_iter = None
    used_prefix = None
    first = None
    for p in prefixes:
        try:
            rec_iter = list_records(cfg["oai"], metadata_prefix=p, max_records=max_records, set_name=set_name)
            first = next(rec_iter, None)
            if first is None:
                result["errors"].append(f"prefix {p}: no records returned")
                continue
            used_prefix = p
            break
        except StopIteration:
            continue
        except Exception as e:  # noqa: BLE001
            result["errors"].append(f"prefix {p}: {e!r}")
            rec_iter = None
    if rec_iter is None:
        return result
    result["used_prefix"] = used_prefix

    records = [first]
    try:
        for rec in rec_iter:
            records.append(rec)
    except Exception as e:  # noqa: BLE001
        result["errors"].append(f"resumption: {e!r}")

    result["records_enumerated"] = len(records)

    for rec in records:
        if result["pdfs_downloaded"] >= samples_wanted:
            break
        landing = record_landing_urls(rec)
        if not landing:
            continue
        pdf_url = None
        for url in landing[:2]:
            if url.lower().endswith(".pdf"):
                pdf_url = url
                break
            try:
                page = polite_get(url)
                if page.status_code == 200 and "pdf" in (page.headers.get("Content-Type", "") + url).lower():
                    if page.url.lower().endswith(".pdf") or "application/pdf" in page.headers.get("Content-Type", ""):
                        pdf_url = page.url
                        break
                if page.status_code == 200:
                    pdf_url = find_pdf_in_page(page.text, page.url)
                    if pdf_url:
                        break
            except Exception as e:  # noqa: BLE001
                result["errors"].append(f"landing {url}: {e!r}")
        if not pdf_url:
            continue
        try:
            dl = download_pdf(pdf_url, dest, site_key,
                              max_bytes=cfg.get("max_mb", 40) * 1024 * 1024)
        except Exception as e:  # noqa: BLE001
            result["errors"].append(f"download {pdf_url}: {e!r}")
            continue
        if not dl["ok"]:
            result["errors"].append(f"download {pdf_url}: {dl.get('error')}")
            continue
        result["pdfs_downloaded"] += 1
        check = verify_text_layer(dl["path"])
        entry = {"pdf_url": pdf_url, "path": dl["path"], "bytes": dl["bytes"],
                 "title": (rec["fields"].get("title") or [""])[0][:120],
                 "text_layer": check}
        result["samples"].append(entry)
        if check["ok"]:
            result["text_layer_verified"] += 1
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("site", choices=sorted(SITES))
    ap.add_argument("--max-records", type=int, default=30)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--set", dest="set_name", default=None)
    args = ap.parse_args()
    result = run_site(args.site, args.max_records, args.samples, args.set_name)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, f"{args.site}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=True, indent=1))
    print(f"RESULT_SAVED {out}")


if __name__ == "__main__":
    main()