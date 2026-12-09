"""Shared helpers for Serbian OCR dataset source parsers.

Politeness rules (owner requirement):
- strictly sequential requests, 3-10 s delay between requests to the same host
- honest User-Agent identifying this as a research dataset crawler
- no aggressive retries of 403/429; back off once, then give up on the site
"""
from __future__ import annotations

import logging
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from urllib.parse import urlparse

import requests

# YUSCII legacy encoding in old Serbian Latin PDFs (^=Č, ~=Ć, |=đ, `=ž, {=š, }=ć, @=Ž, [=Š, ]=Ć, \=Đ)
_YUSCII_WORD_RE = re.compile(r"[A-Za-z][|`^~{}\[\]\\@][A-Za-z]|[|`^~][A-Za-z]{2,}")

# Windows console may be cp1251; never crash on Serbian/Cyrillic titles
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# pypdf warns verbosely about fonts lacking fontTools; keep output readable
logging.getLogger("pypdf").setLevel(logging.ERROR)

# Owner decision 2026-12-08: PDF text-layer extraction/verification uses
# pypdfium2. It is NOT in the base environment (ModuleNotFoundError), but it
# IS already available in the existing doc-generator venv (pypdfium2 5.13.0
# under Documents/GitHub/doc-generator/.venv), so that environment is used;
# no new venv/packages were installed.

USER_AGENT = (
    "ru-ppocrv6-dataset-research/1.0 (+https://github.com/ErshovVE/ru-ppocrv6-small; "
    "OCR training dataset research; contact: owner-managed)"
)

# per-host last request time, so every script run stays polite across invocations
_LAST_REQUEST: dict[str, float] = {}
_MIN_DELAY = 4.0
_MAX_DELAY = 8.0


def polite_get(url: str, session: requests.Session | None = None,
               timeout: float = 60.0, max_tries: int = 2,
               headers: dict | None = None, stream: bool = False) -> requests.Response | None:
    """GET a URL politely. Returns None on give-up (403/429/captcha/err).

    On 403/429: wait a longer backoff once and retry at most once more.
    """
    sess = session or requests.Session()
    host = urlparse(url).netloc.lower()
    now = time.monotonic()
    last = _LAST_REQUEST.get(host)
    if last is not None:
        wait = random.uniform(_MIN_DELAY, _MAX_DELAY) - (now - last)
        if wait > 0:
            time.sleep(wait)
    hdrs = {"User-Agent": USER_AGENT, "Accept-Language": "sr, ru; q=0.8, en; q=0.5"}
    if headers:
        hdrs.update(headers)
    resp = None
    for attempt in range(max_tries):
        try:
            resp = sess.get(url, headers=hdrs, timeout=timeout, allow_redirects=True, stream=stream)
        except requests.RequestException as exc:
            print(f"    network error on {url}: {exc}")
            _LAST_REQUEST[host] = time.monotonic()
            if attempt < max_tries - 1:
                time.sleep(10)
                continue
            return None
        _LAST_REQUEST[host] = time.monotonic()
        if resp.status_code in (429, 403):
            if attempt < max_tries - 1:
                print(f"    HTTP {resp.status_code} on {url} - backing off, one retry only")
                if stream:
                    resp.close()
                time.sleep(30)
                continue
            return resp
        if resp.status_code >= 400:
            print(f"    HTTP {resp.status_code} on {url}")
            return resp
        return resp
    return resp  # last response (likely 403/429); caller decides


def fetch_pdf_bytes(url: str, max_bytes: int, timeout: float = 180.0) -> tuple[bytes | None, str]:
    """Stream-download a PDF with a hard byte cap; abort early if not a PDF or oversized."""
    resp = polite_get(url, timeout=timeout, stream=True)
    if resp is None:
        return None, "network/give-up (None)"
    if resp.status_code != 200:
        code = resp.status_code
        resp.close()
        return None, f"HTTP {code}"
    ct = resp.headers.get("Content-Type", "").lower()
    chunks: list[bytes] = []
    total = 0
    first = True
    try:
        for chunk in resp.iter_content(chunk_size=256 * 1024):
            if not chunk:
                continue
            if first:
                first = False
                if not (chunk.startswith(b"%PDF-") or "application/pdf" in ct):
                    return None, f"not a PDF (Content-Type={ct})"
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                return None, f"too large (>{max_bytes} bytes)"
    except requests.RequestException as exc:
        return None, f"stream error: {exc}"
    finally:
        resp.close()
    if first:
        return None, "empty response"
    return b"".join(chunks), ""


def looks_like_pdf(resp: requests.Response) -> bool:
    ct = resp.headers.get("Content-Type", "").lower()
    head = resp.content[:5]
    return ct == "application/pdf" or head == b"%PDF-"


def pdf_text_report(data: bytes) -> dict:
    """Verify a PDF has an embedded text layer, using pypdfium2.

    Returns dict with: ok, pages, text_chars, sample_text, quality, note.
    quality: 'clean' | 'garbage' | 'none' - a rough judgment of the layer:
    garbage = mostly control/unmapped glyphs (e.g. subset Type1 fonts
    without ToUnicode); clean = readable Cyrillic/Latin text.
    """
    info = {"ok": False, "pages": 0, "text_chars": 0, "cyrillic_chars": 0, "latin_chars": 0,
            "sample_text": "", "quality": "none", "note": ""}
    try:
        import pypdfium2 as pdfium
    except ImportError:
        info["note"] = "pypdfium2 missing - run with the doc-generator venv python"
        return info
    try:
        pdf = pdfium.PdfDocument(data)
    except Exception as exc:  # noqa: BLE001 - report any parse failure honestly
        info["note"] = f"parse error: {exc}"
        return info
    info["pages"] = len(pdf)
    chars = 0
    cyrillic = 0
    latin = 0
    yuscii_hits = 0
    readable = 0   # letters/digits of any script
    control = 0    # C0/C1 control chars = unmapped-glyph garbage marker
    sample = ""
    for i in range(min(len(pdf), 10)):
        page = pdf[i]
        tp = None
        try:
            tp = page.get_textpage()
            text = tp.get_text_range() or ""
        except Exception:  # noqa: BLE001
            text = ""
        finally:
            if tp is not None:
                try:
                    tp.close()
                except Exception:  # noqa: BLE001
                    pass
            page.close()
        stripped = text.strip()
        chars += len(stripped)
        yuscii_hits += len(_YUSCII_WORD_RE.findall(stripped))
        for ch in stripped:
            if "\u0400" <= ch <= "\u04ff":
                cyrillic += 1
            elif ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ch in "ČčĆćĐđŠšŽž":
                latin += 1
            if ch.isprintable() and not ch.isspace():
                readable += 1
            elif ord(ch) < 32 or 0x7F <= ord(ch) <= 0x9F:
                # \t\r\n\f\v are legitimate whitespace, not garbage glyphs
                if ch not in "\t\r\n\f\v":
                    control += 1
        if not sample and stripped:
            sample = stripped[:200]
    pdf.close()
    info["text_chars"] = chars
    info["cyrillic_chars"] = cyrillic
    info["latin_chars"] = latin
    info["yuscii_hits"] = yuscii_hits
    info["sample_text"] = sample
    total = max(readable + control, 1)
    if chars == 0:
        info["quality"] = "none"
        info["note"] = "no extractable text (scanned image PDF?)"
    elif control * 20 > total:  # >5% control chars
        info["quality"] = "garbage"
        info["note"] = ("text layer present but >5% control glyphs "
                        "(subset fonts without ToUnicode?)")
    elif yuscii_hits >= 5:
        info["quality"] = "garbage"
        info["note"] = f"legacy YUSCII-encoded Serbian Latin ({yuscii_hits} hits)"
    else:
        info["quality"] = "clean"
    info["ok"] = info["quality"] == "clean" and chars > 50
    return info


@dataclass
class SiteResult:
    site: str
    url: str
    tried: int = 0
    downloaded: int = 0
    verified: int = 0
    failures: list = field(default_factory=list)


def save_pdf(data: bytes, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)