"""X2: repeated local retrieval timing (same indexes, questions and retrieval configuration as X1).

Measured separately (no Groq, no Europe PMC):
  - embedding_init     : HuggingFaceEmbeddings(all-MiniLM-L6-v2) construction (model from local cache)
  - first_embedding    : first embed_query call after construction
  - index_load         : FAISS.load_local per index, REPS repetitions
  - query_embedding    : emb.embed_query(question), warm
  - warm_retrieval     : full local retrieval = cap_per_article(MMR k=10, fetch_k=30, not_methods), warm
Protocol: 1 warm-up run then REPS measured repetitions per question and index.
End-to-end answer time (Groq / Europe PMC) is NOT measured here; it is reported separately from
FINAL_EVALUATION_RESULTS.csv and the X3 results.
"""
import csv
import logging
import os
import platform
import statistics as st
import sys
import time
import warnings

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
# Submission copy: run from any directory; paths resolve to the repository root.
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

OUT = os.path.join(ROOT, "evaluation", "outputs", "phase2")  # submission copy: new outputs only
os.makedirs(OUT, exist_ok=True)
RAW = os.path.join(OUT, "X2_Raw_Timing_Results.csv")
SUM = os.path.join(OUT, "X2_Timing_Summary.csv")
ENV = os.path.join(OUT, "X2_Environment.txt")
for p in (RAW, SUM, ENV):
    if os.path.exists(p):
        sys.exit(f"refusing to overwrite {p}")
REPS = 10
INDEXES = [("Midterm (6 PDFs)", "vectorstore/db_faiss_6docs"), ("Final (40 docs)", "vectorstore/db_faiss")]
# Submission copy: the midterm index is not distributed; missing indexes are skipped with a notice.
for _label, _path in INDEXES:
    if not os.path.exists(os.path.join(_path, "index.faiss")):
        print(f"NOTE: {_label} index not found at {_path}; skipped")
INDEXES = [(l, p) for l, p in INDEXES if os.path.exists(os.path.join(p, "index.faiss"))]
if not INDEXES:
    sys.exit("no FAISS index found; run python create_memory_for_llm.py --rebuild first")

t_import = time.perf_counter()
import ingest  # noqa: E402
import medibot  # noqa: E402
import torch  # noqa: E402
from langchain_community.vectorstores import FAISS  # noqa: E402
from langchain_huggingface import HuggingFaceEmbeddings  # noqa: E402
import_s = time.perf_counter() - t_import


def main():
    raw = []

    def rec(stage, index, qid, rep, sec):
        raw.append({"stage": stage, "index_version": index, "question_id": qid, "repetition": rep, "seconds": round(sec, 6)})

    qs = [(r["Test ID"], r["Question"]) for r in csv.DictReader(open(os.path.join("evaluation", "results", "midterm", "chatbot_test_results.csv"), encoding="utf-8-sig"))]
    qs.append(("E3", next(r["question"] for r in csv.DictReader(open(os.path.join("evaluation", "results", "final", "FINAL_EVALUATION_RESULTS.csv"), encoding="utf-8-sig")) if r["id"] == "E3")))
    rec("module_imports (once)", "-", "-", 1, import_s)
    t0 = time.perf_counter(); emb = HuggingFaceEmbeddings(model_name=ingest.EMBEDDING_MODEL); rec("embedding_init", "-", "-", 1, time.perf_counter() - t0)
    t0 = time.perf_counter(); emb.embed_query("first call"); rec("first_embedding", "-", "-", 1, time.perf_counter() - t0)
    for label, path in INDEXES:
        FAISS.load_local(path, emb, allow_dangerous_deserialization=True)  # warm-up load (file cache)
        for rep in range(1, REPS + 1):
            t0 = time.perf_counter(); store = FAISS.load_local(path, emb, allow_dangerous_deserialization=True)
            rec("index_load", label, "-", rep, time.perf_counter() - t0)
        for qid, q in qs:
            emb.embed_query(q)
            medibot.cap_per_article(store.max_marginal_relevance_search(q, k=10, fetch_k=30, filter=medibot.not_methods))  # warm-up
            for rep in range(1, REPS + 1):
                t0 = time.perf_counter(); emb.embed_query(q); rec("query_embedding", label, qid, rep, time.perf_counter() - t0)
                t0 = time.perf_counter()
                medibot.cap_per_article(store.max_marginal_relevance_search(q, k=10, fetch_k=30, filter=medibot.not_methods))
                rec("warm_retrieval", label, qid, rep, time.perf_counter() - t0)
        print(label, "done", flush=True)
    with open(RAW, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0])); w.writeheader(); w.writerows(raw)
    groups = {}
    for r in raw:
        groups.setdefault((r["stage"], r["index_version"], r["question_id"]), []).append(r["seconds"])
    for (stage, idx), vals in {}.items():
        pass
    # per (stage, index, question) and pooled per (stage, index)
    pooled = {}
    for (stage, idx, qid), v in groups.items():
        pooled.setdefault((stage, idx, "ALL"), []).extend(v)
    rows = []
    for (stage, idx, qid), v in list(groups.items()) + [(k, v) for k, v in pooled.items() if k[0] in ("warm_retrieval", "query_embedding")]:
        rows.append({"stage": stage, "index_version": idx, "question_id": qid, "n": len(v),
                     "mean_ms": round(st.mean(v) * 1000, 3), "median_ms": round(st.median(v) * 1000, 3),
                     "sd_ms": round(st.stdev(v) * 1000, 3) if len(v) > 1 else "",
                     "min_ms": round(min(v) * 1000, 3), "max_ms": round(max(v) * 1000, 3)})
    with open(SUM, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(ENV, "w", encoding="utf-8") as f:
        f.write(f"date: {time.strftime('%Y-%m-%d %H:%M')}\nplatform: {platform.platform()}\nprocessor: {platform.processor()}\n"
                f"python: {platform.python_version()}\ntorch: {torch.__version__} (threads {torch.get_num_threads()})\n"
                f"faiss/langchain: see Project_File_Inventory.md section 3\nrepetitions: {REPS} (+1 warm-up)\n")
    print("done")


if __name__ == "__main__":
    main()
