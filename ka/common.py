"""Shared polite-fetch helpers for Georgian PDF source parsers.

Hard rules (owner):
- strictly sequential requests, 3-10 s delay between requests to the same host
- honest User-Agent
- never fight 429/403
- stdlib + requests/lxml/pypdf only (already installed, no new installs)
"""
import json
import os
import random
import threading
import time
import urllib.robotparser

import requests

UA = "OuroborosOCR-Research/1.0 (Georgian OCR dataset research; polite sequential scraper; contact: local research project)"
TIMEOUT = 30

_last_request_at = {}  # host -> monotonic timestamp
_host_locks = {}       # host -> threading.Lock (strictly sequential per host)
_host_locks_guard = threading.Lock()
_MIN_DELAY = 4.0
_MAX_DELAY = 8.0


def _lock_for_host(host):
    with _host_locks_guard:
        lock = _host_locks.get(host)
        if lock is None:
            lock = threading.Lock()
            _host_locks[host] = lock
        return lock


def polite_get(url, session=None, headers_extra=None, max_retries=1, stream=False):
    """GET with strictly sequential per-host delay (4-8 s), honest UA. Returns Response or raises."""
    from urllib.parse import urlparse
    host = urlparse(url).netloc.lower()
    sess = session or requests
    headers = {"User-Agent": UA, "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8"}
    if headers_extra:
        headers.update(headers_extra)
    with _lock_for_host(host):
        last = _last_request_at.get(host, 0)
        wait = _MIN_DELAY + random.uniform(0, _MAX_DELAY - _MIN_DELAY) - (time.monotonic() - last)
        if wait > 0:
            time.sleep(wait)
        try:
            resp = sess.get(url, headers=headers, timeout=TIMEOUT, allow_redirects=True, stream=stream)
        finally:
            _last_request_at[host] = time.monotonic()
    return resp


def robots_allows(url, useragent=UA):
    """Best-effort robots.txt check. Returns True when robots.txt is missing/unreadable."""
    from urllib.parse import urlparse
    p = urlparse(url)
    robots_url = f"{p.scheme}://{p.netloc}/robots.txt"
    try:
        resp = requests.get(robots_url, headers={"User-Agent": UA}, timeout=15)
    except requests.RequestException:
        return True
    if resp.status_code >= 400:
        return True  # no robots.txt or unreadable -> proceed politely
    rp = urllib.robotparser.RobotFileParser()
    rp.parse(resp.text.splitlines())
    return rp.can_fetch(useragent, url)


def verify_text_layer(pdf_path, min_chars=200, min_georgian_chars=50):
    """Check a downloaded PDF has an embedded text layer with Georgian text.

    Returns dict(ok, total_chars, georgian_chars, sample) using pypdf (already installed).
    """
    from pypdf import PdfReader
    try:
        reader = PdfReader(pdf_path)
        text_parts = []
        for page in reader.pages[: min(len(reader.pages), 20)]:
            t = page.extract_text() or ""
            text_parts.append(t)
        text = "\n".join(text_parts)
        georgian = sum(
            1 for ch in text if ("\u10d0" <= ch <= "\u10f0") or ("\u1c90" <= ch <= "\u1cbf")
        )
        ok = len(text) >= min_chars and georgian >= min_georgian_chars
        sample = " ".join(text.split())[:300]
        return {"ok": ok, "total_chars": len(text), "georgian_chars": georgian, "sample": sample}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "total_chars": 0, "georgian_chars": 0, "sample": "", "error": str(e)}


def log_line(log_path, entry):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")