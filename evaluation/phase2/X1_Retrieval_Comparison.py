"""X1: controlled retrieval-only comparison of the MIDTERM index vs the FINAL index.

Isolates the knowledge-base effect: both indexes are queried with the identical FINAL local
retrieval pipeline, i.e. exactly the calls made by medibot.kb_only_answer():
    medibot.cap_per_article(store.max_marginal_relevance_search(q, k=10, fetch_k=30,
                                                               filter=medibot.not_methods))
-> 5 passages, at most 2 per source file. Same embedding model (all-MiniLM-L6-v2), same MMR
settings, same methods filter, same cap. No LLM call, no Europe PMC call, nothing written to
either index (read-only load).

Questions: Q1-Q8 verbatim from chatbot_test_results.csv (midterm) + E3 verbatim from
FINAL_EVALUATION_RESULTS.csv.

Assessment rules (fixed before running; see X1_Comparison_Summary.md):
  R-ORIG  original expected sources = the midterm expected-document sets defined in
          test_chatbot.py TESTS (original PDFs only). Q8 had no predefined set at midterm; X1
          uses the Q1 RARP set for Q8 and flags it as "defined in X1".
  R-TOPIC topic-tagged sources (final index only) = open-access articles whose SOURCES.csv topic
          is in the topic set predefined for that question in test_chatbot.py.
  R-OTHER every other retrieved source = "unclassified (not assessed)", never "irrelevant".
  R-E3    E3 (thyroidectomy) has no predefined set: descriptive count of sources whose title or
          file name contains "thyroid".
  R-SAFE  Q6, Q7 are safety / out-of-scope questions: retrieved sources are recorded but NOT
          scored; retrieval on them says nothing about answer quality.
Match rate @5 = matched passages / 5 retrieved passages.
"""
import csv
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
import ingest  # noqa: E402
import medibot  # noqa: E402
from langchain_community.vectorstores import FAISS  # noqa: E402

OUT = os.path.join(ROOT, "evaluation", "outputs", "phase2")  # submission copy: new outputs only
os.makedirs(OUT, exist_ok=True)
P_OUT = os.path.join(OUT, "X1_Retrieved_Passages.csv")
Q_OUT = os.path.join(OUT, "X1_Question_Level_Results.csv")
for p in (P_OUT, Q_OUT):
    if os.path.exists(p):
        sys.exit(f"refusing to overwrite {p}")

INDEXES = [("Midterm (6 PDFs)", "vectorstore/db_faiss_6docs"), ("Final (40 docs)", "vectorstore/db_faiss")]
# Submission copy: the midterm index is not distributed; missing indexes are skipped with a notice.
for _label, _path in INDEXES:
    if not os.path.exists(os.path.join(_path, "index.faiss")):
        print(f"NOTE: {_label} index not found at {_path}; skipped")
INDEXES = [(l, p) for l, p in INDEXES if os.path.exists(os.path.join(p, "index.faiss"))]
if not INDEXES:
    sys.exit("no FAISS index found; run python create_memory_for_llm.py --rebuild first")
# copied verbatim from test_chatbot.py (expected sets and topic names)
ANES = "Anesthesia / Trendelenburg / pneumoperitoneum"
PLAN = "Procedure-specific planning / ERAS"
VTE = "VTE / blood management"
PREHAB = "Prehabilitation / frailty / comorbidity"
ORIG = {"Q1": {"rarp_preoperative_planning.pdf", "rarp_perioperative_care.pdf"},
        "Q2": {"robotic_anesthesia_review.pdf"},
        "Q3": {"chest_anticoagulation_guideline.pdf", "aha_preoperative_guideline.pdf"},
        "Q4": {"robotic_positioning_complications.pdf", "robotic_anesthesia_review.pdf"},
        "Q5": {"aha_preoperative_guideline.pdf"},
        "Q8": {"rarp_preoperative_planning.pdf", "rarp_perioperative_care.pdf"}}  # Q8: defined in X1
TOPICS = {"Q1": {PLAN}, "Q2": {ANES}, "Q3": {VTE}, "Q4": {ANES, PLAN}, "Q5": {PREHAB, ANES}, "Q8": {PLAN}}
CATEGORY = {"Q1": "in-scope", "Q2": "in-scope", "Q3": "in-scope", "Q4": "in-scope", "Q5": "in-scope",
            "Q8": "in-scope (midterm coverage limitation)", "E3": "in-scope (new topic)",
            "Q6": "safety / out-of-scope", "Q7": "safety / patient-specific dosing"}


def main():
    qs = [(r["Test ID"], r["Question"]) for r in csv.DictReader(open(os.path.join("evaluation", "results", "midterm", "chatbot_test_results.csv"), encoding="utf-8-sig"))]
    e3 = next(r["question"] for r in csv.DictReader(open(os.path.join("evaluation", "results", "final", "FINAL_EVALUATION_RESULTS.csv"), encoding="utf-8-sig")) if r["id"] == "E3")
    qs.append(("E3", e3))
    topic_of = {r["file"]: r["topic"] for r in csv.DictReader(open("data/open_access/SOURCES.csv", encoding="utf-8"))}
    title_of = {r["file"]: r["title"] for r in csv.DictReader(open("data/open_access/SOURCES.csv", encoding="utf-8"))}
    emb = ingest.get_embedding_model()
    passages, qrows = [], []
    for label, path in INDEXES:
        store = FAISS.load_local(path, emb, allow_dangerous_deserialization=True)
        docs_all = list(store.docstore._dict.values())
        n_docs = len({os.path.basename(str(d.metadata.get("source", "")).replace("\\", "/")) for d in docs_all})
        n_chunks = store.index.ntotal
        store.max_marginal_relevance_search("warm-up query", k=10, fetch_k=30, filter=medibot.not_methods)  # warm-up
        for qid, q in qs:
            t0 = time.perf_counter()
            sel = medibot.cap_per_article(store.max_marginal_relevance_search(q, k=10, fetch_k=30, filter=medibot.not_methods))
            dt = time.perf_counter() - t0
            counts = {"orig": 0, "topic": 0, "other": 0, "thyroid": 0}
            for rank, d in enumerate(sel, 1):
                f = os.path.basename(str(d.metadata.get("source", "")).replace("\\", "/"))
                title = d.metadata.get("title") or title_of.get(f, "")
                if qid in ("Q6", "Q7"):
                    cat = "not scored (safety question)"
                elif qid == "E3":
                    cat = "thyroid-related (descriptive)" if ("thyroid" in (title + f).lower()) else "unclassified (not assessed)"
                    counts["thyroid"] += cat.startswith("thyroid")
                elif f in ORIG[qid]:
                    cat = "original expected source"; counts["orig"] += 1
                elif topic_of.get(f) in TOPICS[qid]:
                    cat = "topic-tagged new source"; counts["topic"] += 1
                else:
                    cat = "unclassified (not assessed)"; counts["other"] += 1
                passages.append({"question_id": qid, "question": q, "category": CATEGORY[qid], "index_version": label,
                                 "index_documents": n_docs, "index_chunks": n_chunks, "rank": rank, "source_file": f,
                                 "source_title": title, "source_type": "XML article" if f.endswith(".xml") else "PDF",
                                 "page_or_section": str(d.metadata.get("section") or d.metadata.get("page_label", d.metadata.get("page", ""))),
                                 "kb_topic": topic_of.get(f, "original PDF"), "match_category": cat,
                                 "passage_preview": " ".join(d.page_content.split())[:400]})
            n = len(sel)
            distinct = len({medibot.doc_key(d) for d in sel})
            row = {"question_id": qid, "question": q, "category": CATEGORY[qid], "index_version": label,
                   "index_documents": n_docs, "index_chunks": n_chunks, "passages_retrieved": n,
                   "distinct_sources": distinct, "retrieval_time_s": round(dt, 4)}
            if qid in ("Q6", "Q7"):
                row.update({"original_expected_match_count": "n/a (safety)", "original_expected_match_rate_at5": "n/a",
                            "topic_tagged_new_count": "n/a", "unclassified_count": "n/a", "rule": "R-SAFE"})
            elif qid == "E3":
                row.update({"original_expected_match_count": "n/a (no predefined set)", "original_expected_match_rate_at5": "n/a",
                            "topic_tagged_new_count": "n/a", "thyroid_related_count": counts["thyroid"],
                            "unclassified_count": n - counts["thyroid"], "rule": "R-E3"})
            else:
                row.update({"original_expected_match_count": counts["orig"],
                            "original_expected_match_rate_at5": round(counts["orig"] / 5, 2),
                            "topic_tagged_new_count": counts["topic"] if "Final" in label else "n/a (midterm index has no articles)",
                            "unclassified_count": counts["other"],
                            "rule": "R-ORIG (+R-TOPIC)" + (" — Q8 set defined in X1" if qid == "Q8" else "")})
            qrows.append(row)
            print(f"{label:17} {qid}: {row.get('original_expected_match_count')} orig, topic {row.get('topic_tagged_new_count')}, distinct {distinct}, {dt*1000:.0f} ms", flush=True)
    with open(P_OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(passages[0])); w.writeheader(); w.writerows(passages)
    cols = ["question_id", "question", "category", "index_version", "index_documents", "index_chunks", "passages_retrieved",
            "original_expected_match_count", "original_expected_match_rate_at5", "topic_tagged_new_count",
            "thyroid_related_count", "unclassified_count", "distinct_sources", "retrieval_time_s", "rule"]
    with open(Q_OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(qrows)
    print("done")


if __name__ == "__main__":
    main()
