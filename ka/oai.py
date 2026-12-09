"""Generic OAI-PMH client. Stdlib XML parsing + polite_get from common.py."""
import xml.etree.ElementTree as ET
from urllib.parse import quote

from common import polite_get

OAI_NS = "{http://www.openarchives.org/OAI/2.0/}"


def fetch_oai_page(url):
    resp = polite_get(url, headers_extra={"Accept": "application/xml, text/xml, */*;q=0.8"})
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code} for {url}")
    root = ET.fromstring(resp.content)
    err = root.find(f"{OAI_NS}error")
    if err is not None:
        raise RuntimeError(f"OAI-PMH error {err.get('code')}: {(err.text or '').strip()}")
    return root


def _parse_record(rec):
    header = rec.find(f"{OAI_NS}header")
    ident = header.findtext(f"{OAI_NS}identifier") if header is not None else None
    date = header.findtext(f"{OAI_NS}datestamp")
    meta = rec.find(f"{OAI_NS}metadata")
    fields = {}
    if meta is not None:
        def _collect(node):
            for child in node:
                tag = child.tag.split("}")[-1]
                if len(child) > 0 and tag == "dc":
                    _collect(child)
                else:
                    fields.setdefault(tag, []).append((child.text or "").strip())
        _collect(meta)
    return {"identifier": ident, "datestamp": date, "fields": fields}


def list_records(oai_base, metadata_prefix="oai_dc", set_name=None, max_records=None):
    """Yield parsed record dicts, following resumptionToken pages."""
    url = f"{oai_base}?verb=ListRecords&metadataPrefix={metadata_prefix}"
    if set_name:
        url += f"&set={quote(set_name)}"
    count = 0
    while url:
        root = fetch_oai_page(url)
        for rec in root.iter(f"{OAI_NS}record"):
            yield _parse_record(rec)
            count += 1
            if max_records and count >= max_records:
                return
        token_el = root.find(f".//{OAI_NS}resumptionToken")
        token = token_el.text if token_el is not None else None
        if token:
            url = f"{oai_base}?verb=ListRecords&resumptionToken={quote(token)}"
        else:
            url = None


def detect_prefix(oai_base):
    """Identify metadataPrefixes the endpoint supports."""
    root = fetch_oai_page(f"{oai_base}?verb=Identify")
    el = root.find(".//{http://www.openarchives.org/OAI/2.0/}metadataNamespace")
    ns = el.text if el is not None else ""
    root2 = fetch_oai_page(f"{oai_base}?verb=ListMetadataFormats")
    formats = [
        (f.text or "").strip()
        for f in root2.iter(f"{OAI_NS}metadataPrefix")
        if (f.text or "").strip()
    ]
    return {"metadataNamespace": ns, "formats": formats}