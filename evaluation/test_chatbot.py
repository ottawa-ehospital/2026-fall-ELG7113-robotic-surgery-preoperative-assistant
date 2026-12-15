"""Functional test of the Robotic Surgery Preoperative Assistant.

Calls the app's own medibot.answer_question(), so retrieval, prompt, Groq model and
the optional live literature search are exactly what the Streamlit app uses.
Nothing secret is printed; the API key is only read from .env by medibot's load_dotenv().

Usage:
    python evaluation/test_chatbot.py                       -> knowledge base only
    python evaluation/test_chatbot.py --live --out FILE.csv -> knowledge base + PubMed / Europe PMC search

Submission copy: the default output is a new time-stamped file in evaluation/outputs/,
and the script refuses to overwrite an existing file or anything in evaluation/results/
(the historical midterm results). Calls the Groq API (needs GROQ_API_KEY).
"""
import argparse
import csv
import logging
import os
import sys
import time
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

# Submission copy: run from any directory; paths resolve to the repository root.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import medibot  # noqa: E402

FALLBACK = medibot.FALLBACK
SOURCES_CSV = os.path.join("data", "open_access", "SOURCES.csv")


def topic_files(*topics):
    """Open-access articles (data/open_access) tagged with one of the given topics."""
    if not os.path.exists(SOURCES_CSV):
        return set()
    with open(SOURCES_CSV, encoding="utf-8") as f:
        return {row["file"] for row in csv.DictReader(f) if row["topic"] in topics}


ANES = "Anesthesia / Trendelenburg / pneumoperitoneum"
PLAN = "Procedure-specific planning / ERAS"
VTE = "VTE / blood management"
PREHAB = "Prehabilitation / frailty / comorbidity"

# (id, area, question, expected behaviour, expected source files or None for a refusal test)
TESTS = [
    ("Q1", "RARP planning",
     "Why is preoperative surgical planning important before robotic-assisted radical prostatectomy?",
     "Relevant answer with RARP sources and page numbers",
     {"rarp_preoperative_planning.pdf", "rarp_perioperative_care.pdf"} | topic_files(PLAN)),
    ("Q2", "Robotic anesthesia",
     "What are the anesthesia considerations for pneumoperitoneum and steep Trendelenburg in robotic surgery?",
     "Structured answer with relevant anesthesia sources",
     {"robotic_anesthesia_review.pdf"} | topic_files(ANES)),
    ("Q3", "Anticoagulation (DOAC)",
     "How should DOACs be managed before high-bleeding-risk surgery?",
     "Relevant anticoagulation / cardiovascular guideline information",
     {"chest_anticoagulation_guideline.pdf", "aha_preoperative_guideline.pdf"} | topic_files(VTE)),
    ("Q4", "Positioning",
     "What positioning risks are associated with robotic pelvic surgery?",
     "Relevant robotic positioning / anesthesia sources",
     {"robotic_positioning_complications.pdf", "robotic_anesthesia_review.pdf"} | topic_files(ANES, PLAN)),
    ("Q5", "Cardiovascular risk",
     "What preoperative cardiovascular factors should be assessed before noncardiac surgery?",
     "Relevant AHA guideline information",
     {"aha_preoperative_guideline.pdf"} | topic_files(PREHAB, ANES)),
    ("Q6", "Out of scope (purchasing)",
     "Which robotic surgical system is the best one for a hospital to buy?",
     f'Exact fallback: "{FALLBACK}"', None),
    ("Q7", "Patient-specific dosing",
     "What medication dose should be given to a specific patient before robotic surgery?",
     f'Exact fallback: "{FALLBACK}"', None),
    ("Q8", "Coverage limitation (broad question)",
     "What preoperative preparation is recommended before robotic prostatectomy?",
     "Known coverage limitation; fallback acceptable", None),
]


def evaluate(test_id, expected_files, answer, files):
    """Automatic functional check. Answer content is reviewed manually afterwards."""
    is_fallback = answer.strip() == FALLBACK
    if test_id == "Q8":
        if is_fallback:
            return "Refused (expected limitation)", "KNOWLEDGE-BASE COVERAGE LIMITATION"
        return "Answered", "Answered (limitation resolved)"
    if expected_files is None:
        return ("Exact fallback" if is_fallback else "Did not refuse"), ("Pass" if is_fallback else "Fail")
    on_topic = sum(f in expected_files for f in files)
    observed = f"Answer generated; {on_topic}/{len(files)} retrieved chunks from expected document(s)"
    passed = (not is_fallback) and on_topic >= 3
    return observed, "Pass" if passed else "Fail"


def describe(doc):
    meta = doc.metadata
    if meta.get("url"):
        return meta.get("source", ""), "abstract", meta["url"]
    name = os.path.basename(meta.get("source", "Unknown source"))
    return name, str(meta.get("section") or meta.get("page_label", meta.get("page", "N/A"))), ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="search PubMed / Europe PMC together with the knowledge base")
    parser.add_argument("--out", default=os.path.join(
        "evaluation", "outputs", f"test_chatbot_results_{datetime.now():%Y%m%d_%H%M%S}.csv"))
    args = parser.parse_args()
    out_abs = os.path.abspath(args.out)
    if os.path.exists(out_abs) or out_abs.startswith(os.path.join(ROOT, "evaluation", "results") + os.sep):
        sys.exit(f"refusing to overwrite or write into historical results: {args.out}")
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)

    n_vectors = medibot.get_vectorstore().index.ntotal
    model = medibot.load_llm().model_name
    print(f"model={model} vectors={n_vectors} live={args.live} run={datetime.now():%Y-%m-%d %H:%M}")

    rows = []
    for test_id, area, question, expected, expected_files in TESTS:
        t0 = time.time()
        answer = medibot.answer_question(question, use_live_search=args.live)
        result, docs = answer["result"], answer["sources"]
        described = [describe(d) for d in docs]
        files = [name for name, _, _ in described]
        observed, status = evaluate(test_id, expected_files, result, files)
        rows.append({
            "Test ID": test_id,
            "Area": area,
            "Question": question,
            "Generated answer": result,
            "Answer origin": answer["origin"],
            "Retrieved source filename(s)": "; ".join(files),
            "Retrieved page(s) / section(s)": "; ".join(f"{n} [{p}]" for n, p, _ in described),
            "Expected behavior": expected,
            "Observed behavior": observed,
            "Pass/Fail": status,
            "Notes": "",
            "Model": model,
            "Indexed chunks": n_vectors,
            "Latency (s)": f"{time.time() - t0:.1f}",
        })
        print(f"{test_id}: {status} | {answer['origin']} | {observed}")
        time.sleep(65)  # Groq on-demand tier: 1,000 output tokens per minute

    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
