"""X3: re-evaluate midterm questions Q1, Q3, Q5 with the FINAL system (Local and Hybrid mode).

- Question wording is read verbatim from the midterm results file chatbot_test_results.csv.
- Calls medibot.answer_question() unchanged (same retrieval, prompts, model, parameters).
- Auto-add is never invoked (answer_question() does not grow the KB; only the UI toggle does).
- Groq free tier: 65 s between LLM calls. Failed / rate-limited attempts are recorded, then one
  retry is made after another 65 s.
- Outputs (new files only, in this folder): X3_Missing_Questions_Results.csv,
  X3_Full_Answer_Log.txt, X3_Source_Evidence.csv. Existing files are never overwritten.
Run from the project root with the project's .venv Python.
"""
import csv
import datetime
import hashlib
import json
import logging
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
# Submission copy: run from any directory; paths resolve to the repository root.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import medibot  # noqa: E402

OUT = os.path.join(ROOT, "evaluation", "outputs", "phase2")  # submission copy: new outputs only
os.makedirs(OUT, exist_ok=True)
FILES = {k: os.path.join(OUT, v) for k, v in {
    "results": "X3_Missing_Questions_Results.csv", "log": "X3_Full_Answer_Log.txt",
    "sources": "X3_Source_Evidence.csv"}.items()}
for p in FILES.values():
    if os.path.exists(p):
        sys.exit(f"refusing to overwrite {p}")
IDS = ["Q1", "Q3", "Q5"]
SPACING = 65


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def snapshot():
    m = json.load(open(os.path.join(medibot.DB_FAISS_PATH, "manifest.json"), encoding="utf-8"))
    return {"documents": len(m), "chunks": sum(v["chunks"] for v in m.values()),
            "manifest_sha256": sha(os.path.join(medibot.DB_FAISS_PATH, "manifest.json")),
            "medibot_sha256": sha("medibot.py"), "literature_sha256": sha("literature.py")}


def describe(doc):
    m = doc.metadata
    live = medibot.is_live(doc)
    return {"origin_type": "live abstract" if live else ("KB article section" if m.get("section") else "KB PDF page"),
            "source_title": m.get("source") if live else (m.get("title") or os.path.basename(str(m.get("source", "")).replace("\\", "/"))),
            "file": "" if live else os.path.basename(str(m.get("source", "")).replace("\\", "/")),
            "page_or_section": "abstract" if live else str(m.get("section") or m.get("page_label", m.get("page", ""))),
            "evidence_type": medibot.passage_type(doc), "journal": m.get("journal", ""), "year": m.get("year", ""),
            "doi": m.get("doi", ""), "pmid": m.get("pmid", ""), "pmcid": m.get("pmcid", ""), "url": m.get("url", ""),
            "article_key": medibot.doc_key(doc), "passage_text": doc.page_content}


def main():
    questions = {r["Test ID"]: r["Question"] for r in csv.DictReader(open(os.path.join("evaluation", "results", "midterm", "chatbot_test_results.csv"), encoding="utf-8-sig"))}
    llm = medibot.load_llm()
    params = {"model": llm.model_name, "temperature_sent": llm.temperature, "max_tokens": llm.max_tokens}
    before = snapshot()
    start = datetime.datetime.now().isoformat(timespec="seconds")
    log = open(FILES["log"], "w", encoding="utf-8")
    log.write(f"X3 run started {start}\nModel/params: {json.dumps(params)}\nSnapshot before: {json.dumps(before)}\n"
              f"Auto-add: not invoked (answer_question() never grows the KB)\n\n")
    results, sources = [], []
    runs = [(q, mode) for q in IDS for mode in ("Local", "Hybrid")]
    for n, (qid, mode) in enumerate(runs):
        q = questions[qid]
        for attempt in (1, 2):
            t0 = time.time(); ts = datetime.datetime.now().isoformat(timespec="seconds")
            try:
                a = medibot.answer_question(q, use_live_search=(mode == "Hybrid"))
                err = ""
            except Exception as e:  # recorded, never hidden
                a, err = None, f"{type(e).__name__}: {str(e)[:300]}"
            lat = round(time.time() - t0, 2)
            row = {"run_id": f"X3-{qid}-{mode}", "attempt": attempt, "timestamp": ts, "question_id": qid,
                   "question": q, "mode": mode, "status": "error" if a is None else "ok", "error": err,
                   "latency_s": lat, **params, "kb_documents": before["documents"], "kb_chunks": before["chunks"],
                   "manifest_sha256": before["manifest_sha256"], "medibot_sha256": before["medibot_sha256"]}
            if a is not None:
                refused = a["result"].strip() == medibot.FALLBACK
                row.update({"refusal": "Yes (exact fallback)" if refused else "No",
                            "answer_origin": medibot.ORIGIN_LABELS[a["origin"]],
                            "live_records_retrieved": a["live_found"],
                            "live_search_status": "off" if mode == "Local" else (f"failed: {a['live_error']}" if a["live_error"] else "ok"),
                            "passages_used": len(a["sources"]), "distinct_sources": a["unique_sources"],
                            "answer": a["result"]})
                for rank, d in enumerate(a["sources"], 1):
                    sources.append({"run_id": row["run_id"], "question_id": qid, "mode": mode, "rank": rank, **describe(d)})
            results.append(row)
            log.write(f"===== {row['run_id']} attempt {attempt} [{row['status']}] {ts} latency {lat}s\nQ: {q}\n")
            if a is None:
                log.write(f"ERROR: {err}\n\n")
            else:
                log.write(f"Origin: {row['answer_origin']} | live records: {row['live_records_retrieved']} | distinct sources: {row['distinct_sources']} | refusal: {row['refusal']}\n"
                          f"ANSWER:\n{a['result']}\n-- PASSAGES:\n")
                for rank, d in enumerate(a["sources"], 1):
                    x = describe(d)
                    log.write(f"[{rank}] {x['origin_type']} | {x['source_title']} | {x['page_or_section']} | {x['evidence_type']} | {x['url'] or x['file']}\n    {x['passage_text'][:1200]}\n")
                log.write("\n")
            log.flush()
            print(f"{row['run_id']} attempt {attempt}: {row['status']} {lat}s {err[:80]}", flush=True)
            if a is not None:
                break
            time.sleep(SPACING)
        if n < len(runs) - 1:
            time.sleep(SPACING)
    after = snapshot()
    log.write(f"Snapshot after: {json.dumps(after)} ({'unchanged' if after == before else 'CHANGED'})\n")
    log.close()
    cols = ["run_id", "attempt", "timestamp", "question_id", "question", "mode", "status", "error", "refusal",
            "answer_origin", "live_records_retrieved", "live_search_status", "passages_used", "distinct_sources",
            "latency_s", "model", "temperature_sent", "max_tokens", "kb_documents", "kb_chunks", "manifest_sha256",
            "medibot_sha256", "answer"]
    with open(FILES["results"], "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(results)
    with open(FILES["sources"], "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(sources[0]) if sources else ["run_id"]); w.writeheader(); w.writerows(sources)
    print("snapshot", "unchanged" if after == before else "CHANGED", "| done")


if __name__ == "__main__":
    main()
