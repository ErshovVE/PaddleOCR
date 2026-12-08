"""Probe candidate Georgian sites: robots.txt + homepage, one request pair per host, sequential."""
import json
import re
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import polite_get, robots_allows  # noqa: E402

CANDIDATES = [
    ("matsnevisi", "https://matsnevisi.gov.ge"),
    ("matsne", "https://matsne.gov.ge"),
    ("geostat", "https://www.geostat.ge"),
    ("parliament", "https://parliament.ge"),
    ("npl", "https://www.npl.gov.ge"),
    ("nationallibrary", "https://nationallibrary.gov.ge"),
    ("iliauni", "https://www.iliauni.edu.ge"),
    ("gtug", "https://www.gtug.edu.ge"),
    ("freeuni", "https://www.freeuni.edu.ge"),
    ("tsu", "https://www.tsu.ge"),
    ("gmsa", "https://gmsa.gov.ge"),
    ("napr_publicregistry", "https://napr.gov.ge"),
    ("civil", "https://civil.ge"),
    ("georgianjournal", "https://georgianjournal.gov.ge"),
    ("mephis_env", "https://www.mepa.gov.ge"),
    ("moeseducation", "https://mozebisecemotavazeba?"),  # placeholder skip
    ("nea", "https://www.nea.gov.ge"),
    ("unicef_georgia", "https://www.unicef.org/georgia"),
    ("gpb_ge", "https://gpb.ge"),
    ("nao", "https://nao.gov.ge"),
    ("statechancery", "https://statechancery.gov.ge"),
    ("gda_ge", "https://www.gda.gov.ge"),
    ("mpob", "https://www.mpob.gov.ge"),
    ("legislation", "https://legislation.gov.ge"),
]

out = {}
for name, base in CANDIDATES:
    if "?" in base:
        continue
    entry = {"base": base}
    try:
        entry["robots_ok"] = robots_allows(base + "/")
        resp = polite_get(base + "/")
        entry["home_status"] = resp.status_code
        entry["final_url"] = resp.url
        entry["content_type"] = resp.headers.get("Content-Type", "")
        m = re.search(r"<title[^>]*>(.*?)</title>", resp.text[:5000], re.S | re.I)
        entry["title"] = (m.group(1).strip()[:120] if m else "")
        entry["html_has_pdf_links"] = len(re.findall(r'href="[^"]*\.pdf', resp.text, re.I))
    except Exception as e:  # noqa: BLE001
        entry["error"] = repr(e)[:200]
    out[name] = entry
    print(name, "->", entry.get("home_status", entry.get("error")), entry.get("title", "")[:60], flush=True)

os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples"), exist_ok=True)
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_results.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("DONE")