"""Grow the knowledge base with open-access full-text articles from Europe PMC.

    python fetch_open_access.py search "robotic prostatectomy perioperative" --max 5
    python fetch_open_access.py download PMC1234567 PMC7654321 --topic "Anesthesia"

Only Creative Commons-licensed open-access articles are downloaded, as JATS XML
from the official Europe PMC REST API (the website's PDF links sit behind a bot
challenge). Each file is checked to be a parsable <article> and logged in
data/open_access/SOURCES.csv.
Run create_memory_for_llm.py afterwards to index the new files.
"""
import argparse
import csv
import os
import re

import requests
from defusedxml import ElementTree

SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
FULLTEXT_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
OUT_DIR = os.path.join("data", "open_access")
SOURCES_CSV = os.path.join(OUT_DIR, "SOURCES.csv")
FIELDS = ["file", "title", "authors", "journal", "year", "doi", "pmcid", "license", "topic", "url"]
MAX_BYTES = 25 * 1024 * 1024


def search(terms, max_results=5, since=2015):
    query = (f"({terms}) AND OPEN_ACCESS:y AND HAS_FT:y AND IN_EPMC:y "
             f"AND (LICENSE:\"cc\" OR LICENSE:\"cc by\" OR LICENSE:\"cc by-nc\" OR LICENSE:\"cc by-nc-nd\" OR LICENSE:\"cc0\") "
             f"AND PUB_YEAR:[{since} TO 2026]")
    r = requests.get(SEARCH_URL, params={"query": query, "format": "json", "resultType": "core",
                                         "pageSize": max_results}, timeout=20)
    r.raise_for_status()
    return r.json().get("resultList", {}).get("result", [])


def lookup(pmcid):
    r = requests.get(SEARCH_URL, params={"query": f"PMCID:{pmcid}", "format": "json", "resultType": "core"}, timeout=20)
    r.raise_for_status()
    results = r.json().get("resultList", {}).get("result", [])
    return results[0] if results else None


def describe(item):
    journal = (item.get("journalInfo") or {}).get("journal", {}).get("title", "")
    return {"title": item.get("title", "").strip(), "authors": (item.get("authorString") or "")[:120],
            "journal": journal, "year": item.get("pubYear", ""), "doi": item.get("doi", ""),
            "pmcid": item.get("pmcid", ""), "license": item.get("license", ""),
            "url": f"https://europepmc.org/article/PMC/{item.get('pmcid', '')}"}


def safe_name(meta):
    slug = re.sub(r"[^a-z0-9]+", "_", meta["title"].lower()).strip("_")[:60]
    return f"{meta['pmcid']}_{slug}.xml"


def download(pmcid, topic):
    item = lookup(pmcid)
    if not item:
        return f"{pmcid}: not found"
    meta = describe(item)
    if not meta["license"].lower().startswith("cc"):
        return f"{pmcid}: skipped, licence '{meta['license']}' is not Creative Commons"
    r = requests.get(FULLTEXT_URL.format(pmcid=pmcid), timeout=60)
    data = r.content
    if r.status_code != 200 or len(data) > MAX_BYTES:
        return f"{pmcid}: skipped, no full text (HTTP {r.status_code}, {len(data)} bytes)"
    try:
        root = ElementTree.fromstring(data)
        sections = len(root.findall(".//body//sec"))
    except Exception as e:
        return f"{pmcid}: skipped, unparsable XML ({e})"
    if root.tag != "article" or root.find(".//body") is None:
        return f"{pmcid}: skipped, no article body in full text"

    os.makedirs(OUT_DIR, exist_ok=True)
    meta["file"] = safe_name(meta)
    meta["topic"] = topic
    with open(os.path.join(OUT_DIR, meta["file"]), "wb") as f:
        f.write(data)

    rows = []
    if os.path.exists(SOURCES_CSV):
        with open(SOURCES_CSV, encoding="utf-8", newline="") as f:
            rows = [row for row in csv.DictReader(f) if row["pmcid"] != pmcid]
    rows.append({k: meta.get(k, "") for k in FIELDS})
    with open(SOURCES_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return f"{pmcid}: saved {meta['file']} ({sections} sections, {meta['license']})"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("terms")
    s.add_argument("--max", type=int, default=5)
    d = sub.add_parser("download")
    d.add_argument("pmcids", nargs="+")
    d.add_argument("--topic", default="")
    args = parser.parse_args()

    if args.cmd == "search":
        for item in search(args.terms, args.max):
            m = describe(item)
            print(f"{m['pmcid']:<12} {m['year']}  {m['license']:<10} {m['journal'][:28]:<28}  {m['title'][:110]}")
    else:
        for pmcid in args.pmcids:
            print(download(pmcid, args.topic))
