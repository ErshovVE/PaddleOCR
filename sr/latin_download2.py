# sr/latin_download2.py — download verified latin sr PDFs (from recon 2026-12-08).
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _common import fetch_pdf_bytes, pdf_text_report, save_pdf  # noqa: E402

MAX_PDF_BYTES = 25 * 1024 * 1024

OUT = os.path.join(HERE, "documents", "latin")
os.makedirs(OUT, exist_ok=True)

URLS = [f"http://www.eskupstina.novipazar.rs/images/dokumenti/sluzbeni_list/latinica_{n}-15.pdf"
        for n in range(1, 13)]
URLS += [f"https://subotica.ls.gov.rs/documents/sluzbeni_list/su_sl_{y}_{n}_sr.pdf"
         for y, hi in [(2016, 44), (2017, 37), (2018, 29), (2019, 15)] for n in range(1, hi + 1)]
# 2019_9 was not latin/missing in recon
URLS = [u for u in URLS if "su_sl_2019_9_" not in u]

target = int(sys.argv[1]) if len(sys.argv) > 1 else 40
manifest_path = os.path.join(OUT, "latin_manifest.json")
manifest = {}
if os.path.exists(manifest_path):
    manifest = json.load(open(manifest_path, encoding="utf-8"))

saved = 0
for url in URLS:
    if saved >= target:
        break
    name = re.sub(r"[^\w.-]", "_", os.path.basename(url))
    dest = os.path.join(OUT, name)
    if os.path.exists(dest):
        manifest.setdefault(name, url)
        saved += 1
        continue
    data, err = fetch_pdf_bytes(url, MAX_PDF_BYTES, timeout=180)
    if data is None:
        print(f"SKIP {url} ({err})", flush=True)
        continue
    rep = pdf_text_report(data)
    if rep["quality"] == "clean" and rep["latin_chars"] > rep["cyrillic_chars"] * 3 and rep["latin_chars"] >= 50:
        save_pdf(data, dest)
        manifest[name] = url
        saved += 1
        print(f"saved {name} ({len(data)} bytes, lat={rep['latin_chars']})", flush=True)
    else:
        print(f"REJECT {url} (quality={rep['quality']} lat={rep['latin_chars']} cyr={rep['cyrillic_chars']})", flush=True)

json.dump(manifest, open(manifest_path, "w", encoding="utf-8"), indent=1)
print(f"TOTAL {len(manifest)} in manifest, {saved} this run", flush=True)