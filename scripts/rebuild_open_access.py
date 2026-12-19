"""Recreate the 34 open-access JATS-XML articles of the final knowledge base.

    python scripts/rebuild_open_access.py              # download missing articles only
    python scripts/rebuild_open_access.py --dry-run    # show what would be done, download nothing
    python scripts/rebuild_open_access.py --only PMC9314274 PMC5061107
    python scripts/rebuild_open_access.py --overwrite  # re-download even if the file exists

The source inventory data/open_access/SOURCES.csv is read only and never rewritten.
Each article is looked up in Europe PMC with the existing fetch_open_access.lookup() /
describe() helpers, accepted only if its current licence is Creative Commons, downloaded from
the official fullTextXML endpoint, and validated as a parsable JATS <article> with a <body>
(the same checks as fetch_open_access.download()). Files are saved under the exact file name
in SOURCES.csv, so ingest.py and data/manifest_reference.json can be compared directly.
Existing files are never overwritten unless --overwrite is given. A report of every article
(saved / skipped / failed / hash match) is written to data/open_access/rebuild_report.csv.

Europe PMC records can change; a different XML version gives a different SHA-256 and possibly
a different chunk count. Run `python create_memory_for_llm.py --rebuild` afterwards.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import requests  # noqa: E402
from defusedxml import ElementTree  # noqa: E402

import fetch_open_access as foa  # noqa: E402  (existing acquisition implementation)

OUT_DIR = os.path.join(ROOT, "data", "open_access")
SOURCES_CSV = os.path.join(OUT_DIR, "SOURCES.csv")
MANIFEST_REF = os.path.join(ROOT, "data", "manifest_reference.json")
REPORT_CSV = os.path.join(OUT_DIR, "rebuild_report.csv")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def expected_hashes():
    if not os.path.exists(MANIFEST_REF):
        return {}
    with open(MANIFEST_REF, encoding="utf-8") as f:
        ref = json.load(f)
    return {os.path.basename(x["path"]): x["sha256"] for x in ref.get("files", [])}


def fetch_validated(pmcid):
    """Return (xml_bytes, licence, message). xml_bytes is None when the article is rejected."""
    item = foa.lookup(pmcid)
    if not item:
        return None, "", "not found in Europe PMC"
    meta = foa.describe(item)
    licence = meta["license"] or ""
    if not licence.lower().startswith("cc"):
        return None, licence, f"licence '{licence}' is not Creative Commons"
    r = requests.get(foa.FULLTEXT_URL.format(pmcid=pmcid), timeout=60)
    data = r.content
    if r.status_code != 200 or len(data) > foa.MAX_BYTES:
        return None, licence, f"no full text (HTTP {r.status_code}, {len(data)} bytes)"
    try:
        root = ElementTree.fromstring(data)
    except Exception as e:
        return None, licence, f"unparsable XML ({e})"
    if root.tag != "article" or root.find(".//body") is None:
        return None, licence, "no article body in full text"
    return data, licence, "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="PMCID", help="process only these PMCIDs")
    ap.add_argument("--overwrite", action="store_true", help="replace files that already exist")
    ap.add_argument("--dry-run", action="store_true", help="list actions without downloading")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between Europe PMC requests")
    args = ap.parse_args()

    with open(SOURCES_CSV, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if args.only:
        wanted = {p.upper() for p in args.only}
        rows = [r for r in rows if r["pmcid"].upper() in wanted]
    expected = expected_hashes()
    os.makedirs(OUT_DIR, exist_ok=True)

    report, seen = [], set()
    for r in rows:
        pmcid, name = r["pmcid"], r["file"]
        target = os.path.join(OUT_DIR, name)
        entry = {"pmcid": pmcid, "file": name, "inventory_licence": r["license"], "current_licence": "",
                 "status": "", "message": "", "sha256": "", "matches_reference": ""}
        if pmcid in seen:
            entry.update(status="skipped", message="duplicate PMCID in inventory")
            report.append(entry)
            continue
        seen.add(pmcid)

        if os.path.exists(target) and not args.overwrite:
            with open(target, "rb") as f:
                h = sha256(f.read())
            entry.update(status="exists", message="kept existing file (use --overwrite to replace)", sha256=h,
                         matches_reference=str(h == expected.get(name)) if name in expected else "n/a")
        elif args.dry_run:
            entry.update(status="would-download", message="dry run")
        else:
            try:
                data, licence, msg = fetch_validated(pmcid)
            except requests.RequestException as e:
                data, licence, msg = None, "", f"network error: {e}"
            entry["current_licence"] = licence
            if data is None:
                entry.update(status="failed", message=msg)
            else:
                tmp = target + ".part"
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, target)
                h = sha256(data)
                entry.update(status="saved", message=msg, sha256=h,
                             matches_reference=str(h == expected.get(name)) if name in expected else "n/a")
            time.sleep(args.delay)
        report.append(entry)
        print(f"{pmcid:<12} {entry['status']:<15} hash-match={entry['matches_reference'] or '-':<5} {entry['message']}")

    with open(REPORT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0]) if report else ["pmcid"])
        w.writeheader()
        w.writerows(report)

    counts = {}
    for e in report:
        counts[e["status"]] = counts.get(e["status"], 0) + 1
    mism = [e["pmcid"] for e in report if e["matches_reference"] == "False"]
    print(f"\nSummary: {counts}. Report: {os.path.relpath(REPORT_CSV, ROOT)}")
    if mism:
        print(f"{len(mism)} file(s) differ from the reference hashes (source record may have changed): {', '.join(mism)}")
    failed = [e for e in report if e["status"] == "failed"]
    if failed:
        print(f"{len(failed)} article(s) unavailable; see the report.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
