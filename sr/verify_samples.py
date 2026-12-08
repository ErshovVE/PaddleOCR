"""Re-verify all downloaded sample PDFs with pypdfium2 (owner decision 2026-12-08).

Run with the existing doc-generator venv (pypdfium2 5.13.0 is already there):
  doc-generator/.venv/Scripts/python.exe sr/verify_samples.py
Prints per-file: pages, text_chars, quality (clean/garbage/none), sample.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from _common import pdf_text_report  # noqa: E402

SAMPLES = os.path.join(os.path.dirname(__file__), "samples")


def main() -> None:
    for site in sorted(os.listdir(SAMPLES)):
        site_dir = os.path.join(SAMPLES, site)
        if not os.path.isdir(site_dir):
            continue
        for name in sorted(os.listdir(site_dir)):
            if not name.lower().endswith(".pdf"):
                continue
            path = os.path.join(site_dir, name)
            with open(path, "rb") as fh:
                data = fh.read()
            rep = pdf_text_report(data)
            print(f"{site}/{name}: pages={rep['pages']} chars={rep['text_chars']} "
                  f"quality={rep['quality']}")
            print(f"    sample: {rep['sample_text'][:120]!r}")
            if rep["note"]:
                print(f"    note: {rep['note']}")


if __name__ == "__main__":
    main()