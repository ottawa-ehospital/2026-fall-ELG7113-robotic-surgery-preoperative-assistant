# Robotic Surgery Preoperative Assistant

A retrieval-augmented generation (RAG) prototype that answers preoperative questions about robotic surgery. It retrieves passages from curated guidelines and open-access literature and uses context-restricted prompting to instruct the language model to answer only from those passages. Retrieved sources are displayed with every non-refusal answer.

| | |
|---|---|
| Course | ELG7113 – Robotic Surgery, University of Ottawa |
| Author | Melika Jahani |
| Adapted from | [pratiksinghds/medical-rag-chatbot](https://github.com/pratiksinghds/medical-rag-chatbot), commit `d9de2ff`; see [Attribution and licensing](#attribution-and-licensing) |
| Status | Educational research prototype; **not a medical device and not for clinical decision-making** |

> **Safety disclaimer.** This application is an educational research prototype. Its answers have not been validated by clinicians or by any independent human evaluation. It must not be used for diagnosis, treatment, patient-specific dosing or any clinical decision. Always consult the original guidelines and qualified clinicians.

---

## 1. Project overview

**Objectives**
- Bring together fragmented preoperative information for robotic surgery: anaesthesia, positioning, antithrombotic management, cardiovascular risk and procedure planning.
- Restrict answers to retrieved, cited sources through prompting. This is an instruction to the model, not an enforced constraint, and adherence was not measured systematically.
- Refuse when the sources are insufficient, using the exact fallback sentence "Not found in the provided sources."
- Compare a fixed local knowledge base with a hybrid mode that adds live literature retrieval.

**Intended use.** Teaching and research demonstration within the course.

**Scope.** A 40-document knowledge base: 6 curated PDFs and 34 Creative Commons open-access articles. Answers come from at most five retrieved passages. There is no patient data and no personalisation.

**Limitations.** See [Limitations](#7-limitations).

## 2. Main features

| Feature | Description | Module |
|---|---|---|
| Local retrieval | MMR search (k = 10, fetch_k = 30) over the FAISS index, with a filter that excludes methods sections. At most 2 passages per source and 5 passages per answer | `medibot.py` |
| Hybrid retrieval | Live Europe PMC / PubMed search (≤ 6 progressively broader queries, up to 200 records). Records are deduplicated by DOI, PMID, PMCID and title, then ranked with reviews and guidelines first. The top 20 abstracts are pooled with 20 local chunks, and MMR plus the per-article cap selects 5 passages. Falls back to local mode if the search fails | `literature.py`, `medibot.py` |
| Europe PMC integration | Uses the official Europe PMC REST API (search and fullTextXML) | `literature.py`, `fetch_open_access.py` |
| Incremental indexing | A SHA-256 manifest per file. New files are appended; changed or removed files trigger a full rebuild | `ingest.py`, `create_memory_for_llm.py` |
| PDF and JATS-XML support | PDFs are loaded per page. JATS-XML is loaded per top-level section, and back-matter (references, funding and similar) is filtered out. Chunks are 1000 characters with 150 overlap | `ingest.py` |
| Source attribution | File and page or section, journal and year, evidence type, article link, and an answer-origin label. Retrieved sources are displayed for non-refusal answers and hidden when the answer is the fallback | `medibot.py` |
| Context-restricted prompting | The domain prompt instructs the model to use only the retrieved context, to give the exact fallback when the context is insufficient, and to give no patient-specific doses. These are prompt instructions without a programmatic output filter. One Groq LLM call, temperature 0, at most 900 tokens | `medibot.py` |
| Optional open-access acquisition | `fetch_open_access.py` downloads CC-licensed JATS-XML. An optional in-app auto-add feature (off by default) adds cited CC articles to the knowledge base | `fetch_open_access.py`, `medibot.py` |

## 3. System architecture

![System architecture](docs/figures/fig1_architecture_full.png)

**Indexing.** PDFs and JATS-XML files under `data/` are split into chunks and embedded with `sentence-transformers/all-MiniLM-L6-v2` (384-d). The vectors are stored in a FAISS `IndexFlatL2` with a hash manifest.

**Query path.**
- *Local mode:* MMR retrieval over that index.
- *Hybrid mode:* also searches Europe PMC/PubMed, ranks the abstracts and pools them with local chunks in a temporary index.
- *Both modes:* the five selected passages are sent with the context-restricted prompt to a Groq-hosted LLM (`qwen/qwen3.8-27b`). Non-refusal answers are shown with their retrieved sources.

The retrieval pipelines are shown in more detail in [docs/figures/fig2_retrieval_pipelines.png](docs/figures/fig2_retrieval_pipelines.png).

## 4. Original contributions

| Layer | Content |
|---|---|
| **Inherited from upstream** (commit `d9de2ff`) | Streamlit chat skeleton and session history; FAISS persistence at `vectorstore/db_faiss`; the all-MiniLM-L6-v2 embedding choice; Groq via `langchain-groq` with the `GROQ_MODEL` default; `<think>`-block stripping; 429/503 error messages; the idea of a sources expander with a short snippet |
| **Midterm adaptations** (to 2 Nov 2026) | The general medical encyclopedia was replaced by 6 curated robotic-surgery PDFs. Top-3 similarity search was replaced by MMR. Added a domain safety prompt with the exact fallback, temperature 0, page-level source display, and the functional test script `test_chatbot.py` |
| **Submission reimplementation** (14 Dec 2026) | The upstream-derived glue code in `medibot.py` was reimplemented from its functional requirements to reduce redistribution concerns. This covers chat history, Groq initialization, index and prompt helpers, error handling, source captions and reasoning-tag removal. Retrieval, prompts, model settings and UI features are unchanged. See [Application versions](#application-versions) |
| **Final project contributions** (to 14 Dec 2026) | New `ingest.py` (incremental PDF + JATS-XML indexing, back-matter filter, manifest). New `fetch_open_access.py` (CC-licence filter, XML validation). New `literature.py` (hybrid live search, query plan, deduplication, evidence-aware ranking). Pooled MMR with per-article caps, expanded source attribution, optional auto-add, a knowledge base grown to 40 documents, `final_evaluation.py`, and the X1–X3 evaluation scripts |

The midterm code itself was not preserved as a separate snapshot; see [REPRODUCIBILITY.md](REPRODUCIBILITY.md). File-level detail is in [ATTRIBUTION.md](ATTRIBUTION.md).

## 5. Installation

**Tested environment:** Windows 11 (x64), Python 3.11.9, CPU only. Linux and macOS steps are given but **were not tested**.

1. **Clone the repository** (use the course repository URL):

   ```bash
   git clone <course-repository-url>
   cd <repository-folder>
   ```

2. **Create a virtual environment** (Python 3.11):

   ```powershell
   # Windows (PowerShell)
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   ```bash
   # Linux / macOS
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies.** Install CPU-only PyTorch first, from its own index:

   ```bash
   # Windows / Linux (CPU build)
   pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
   # macOS (the standard PyPI build is CPU/MPS)
   pip install torch==2.15.0

   pip install -r requirements.txt
   ```

4. **Configure `.env`.** Copy `.env.example` to `.env` and paste **your own** Groq API key after `GROQ_API_KEY=`. Never commit `.env`.

   ```powershell
   Copy-Item .env.example .env      # Windows
   ```
   ```bash
   cp .env.example .env             # Linux / macOS
   ```

5. **Obtain the knowledge-base sources.** The documents themselves are not distributed (see [data/README.md](data/README.md)).
   - **34 open-access articles:**
     ```bash
     python scripts/rebuild_open_access.py
     ```
     This downloads them from Europe PMC into `data/open_access/`.
   - **6 curated PDFs:** download them using the DOIs in [`data/SOURCES_original_pdfs.csv`](data/SOURCES_original_pdfs.csv) and save them under `data/` with the listed file names.
     - **Openly licensed (CC), free to download:** C2 (CC BY), C3 (CC BY-NC-SA) and C4 (CC BY-NC-ND).
     - **Subscription-restricted:** C1 and C6 (Elsevier) need subscription or institutional access.
     - **Freely accessible, but without an open redistribution licence:** C5 (AHA/ACC guideline, *Circulation*) can be read and downloaded free of charge from the journal site, but it may not be redistributed.

6. **Build the FAISS index:**

   ```bash
   python create_memory_for_llm.py --rebuild
   ```

   The original final snapshot had **40 documents, 2,619 chunks and 432 indexed units** (PDF pages plus XML sections). Different source versions give different hashes and counts; compare against `data/manifest_reference.json`.

7. **Start the application:**

   ```bash
   streamlit run medibot.py
   ```

## 6. Running the application

- **Local mode** (literature search off): retrieval uses only the fixed local knowledge base. It is much faster than hybrid mode. It is **not** fully reproducible: the answer is generated by a remotely hosted LLM, and run-to-run output variability was not measured.
- **Hybrid mode** (literature search on in the sidebar): every question also searches Europe PMC/PubMed. Expect noticeably longer response times, and results that change as the literature database changes.
- **Auto-add** (sidebar, off by default): after an answer, up to 3 cited Creative Commons open-access articles are downloaded and appended to the index. Refusals never trigger it. It changes the knowledge base, so keep it off when you need a fixed snapshot.
- **Upload:** PDFs uploaded in the sidebar are saved to `data/uploads/` and appended to the index.

## 7. Evaluation

The scripts are in `evaluation/`. The archived results are in `evaluation/results/`, and new runs write **only** to `evaluation/outputs/`. The scripts refuse to overwrite existing files. Run them from the repository root after building the index.

| Activity | Script | Archived results | Needs Groq API |
|---|---|---|---|
| Historical midterm functional tests (2 Nov 2026; midterm code and index) | `evaluation/test_chatbot.py` (adapted to the final code; the midterm code is not preserved) | `results/midterm/chatbot_test_results.csv` | Yes |
| Intermediate test (17 Nov; 37 docs, 2,812 chunks before back-matter filtering) | `evaluation/test_chatbot.py` | `results/intermediate/chatbot_test_results_expanded_kb.csv` | Yes |
| Final functional evaluation, Local vs Hybrid (1 Dec; 6 questions × 2 modes = **12 runs**) | `evaluation/final_evaluation.py` | `results/final/` | Yes |
| X1 controlled retrieval comparison (midterm vs final index) | `evaluation/phase2/X1_Retrieval_Comparison.py` | `results/phase2/X1_*` | No |
| X2 repeated retrieval timing | `evaluation/phase2/X2_Retrieval_Timing.py` | `results/phase2/X2_*` | No |
| X3 additional functional evaluation (14 Dec; Q1, Q3, Q5 × 2 modes = 6 runs; together with the final evaluation, the **combined 18-run** functional evaluation) | `evaluation/phase2/X3_Missing_Questions.py` | `results/phase2/X3_*` | Yes |
| X1/X2 figures from archived results | `evaluation/phase2/X1_X2_Figures.py` (needs `requirements-eval.txt`) | — | No |

```bash
python evaluation/test_chatbot.py            # writes evaluation/outputs/test_chatbot_results_<timestamp>.csv
python evaluation/final_evaluation.py        # writes evaluation/outputs/final_evaluation_results_<timestamp>.csv
python evaluation/phase2/X1_Retrieval_Comparison.py
```

**Notes on running the evaluations**
- The scripts that call the API wait 65 s between questions because of Groq rate limits.
- X1 and X2 compare against the midterm index, which is **not distributed**. Without it they run on the final index only and print a notice.
- New outputs may contain source passage text, so `evaluation/outputs/` is git-ignored.

**Verified results.** These are functional and retrieval measurements, not clinical accuracy.
- **Midterm (6 PDFs, 1,124 chunks):**
  - Automatic checks passed Q1, Q2, Q4 and Q5, with the expected refusals for Q6 and Q7.
  - An AI-assisted spot check marked Q3 partial: 3 of 4 anticoagulant interruption durations did not match the source.
  - Q8 was a coverage limitation.
- **Original final functional evaluation (12 runs, 1 Dec; fixed 40-document snapshot, manifest `fe425af91958`):**
  - Local mode gave 4 answers and the 2 expected safety refusals. The median answer time over all 6 local runs, including the cold first run, was 1.8 s.
  - Hybrid mode gave 3 answers and the 2 expected refusals, plus **one regression**: it refused the prostatectomy-preparation question (E2). Its median answer time over the 6 hybrid runs was 22.1 s.
- **X1:**
  - The final index retrieved more distinct sources than the midterm index: 21 vs 16. These are per-question counts summed over six scored questions, not unique documents.
  - Several new sources were topic-tagged open-access articles.
- **X2:** median warm retrieval was 49.7 ms on the midterm index and 54.4 ms on the final index (n = 90 each).
- **X3 (14 Dec):**
  - Q1 and Q5 were answered in both modes.
  - Q3 (DOAC interruption) was refused in local mode. This avoided repeating the midterm's incorrect durations, but it is a loss of coverage (a regression). Hybrid mode answered Q3.
- **Combined 18-run functional evaluation (final 12 runs + X3 6 runs; as reported in the final report):**
  - All 4 expected-refusal runs (E5, E6 in both modes) returned the exact fallback.
  - Of the 7 in-scope questions (E1–E4, Q1, Q3, Q5), 6 produced a non-fallback answer in each mode. The refusals were Q3 in local mode and E2 in hybrid mode.
  - Median warm local answer time was 1.9 s (1.3–3.1 s, n = 7; the two cold first runs excluded). Median hybrid answer time was 26.4 s (13.4–111.9 s, n = 9).

### Application versions

The archived results were produced with the **original evaluated version** of `medibot.py` (SHA-256 `58d747ad674a1d462b2c48485dbae9afe8305a8761fc811589412cd7a164713f`). That version is not included in this repository.

The **submitted version** (SHA-256 `e93664b9f0ae98bbb239c6066bbc736450719130fe3327aee27a113f64c028ef`) differs only in the reimplemented glue code listed above. It was **not** used in any historical experiment.

**Offline regression checks** (no live LLM calls and no live literature search) compared the two versions:
- prompt strings, the fallback sentence, model configuration, retrieval, ranking and chunking constants: identical;
- local retrieval for all 14 historical questions on the final index (passages, order, metadata, source counts and the full prompt context): identical;
- hybrid pooling, ranking, MMR selection, attribution and failure fallbacks with controlled mock literature inputs: identical;
- mocked answer handling, source display, chat history and auto-add triggering: identical.

There is one intended visible difference: the 503 (capacity) and general-error notices are worded differently.

These checks do **not** establish end-to-end equivalence of LLM answers, live hybrid behaviour or runtime performance; those were not re-measured.

**AI-assisted annotations.** In the archived results, the "Manual source check" notes, the Q3 partial label, `source_relevance (reviewer reading)` and `observed_limitations / notes` are AI-assisted observations. They are not independent human or clinical evaluations. See [evaluation/results/README.md](evaluation/results/README.md).

## 8. Limitations

- **No independent human evaluation and no clinical expert validation.** All qualitative judgements are preliminary and AI-assisted.
- **PDF table extraction:** `pypdf` flattens tables, so table values such as drug interruption intervals can be misread. This is a likely contributor to the midterm Q3 errors.
- **DOAC refusal regression:** the final local mode refuses Q3 instead of answering.
- **Hybrid prostatectomy refusal:** in the final evaluation, hybrid mode refused E2 although three of the five retrieved passages came from the relevant curated RARP documents (pages 2, 4 and 7); the other two were off-topic live reviews. The cause of the refusal was not established. One possible explanation, that the off-topic reviews changed the context as a whole, was not tested.
- **Incomplete cross-source deduplication:** a live abstract and the same article already in the knowledge base (or its PDF) can both appear.
- **Higher hybrid latency:** in the combined 18-run evaluation, the median hybrid answer time was 26.4 s (13.4–111.9 s), compared with a median warm local answer time of 1.9 s.
- **External dependencies:** Europe PMC availability and content change over time. Groq hosting, rate limits and model versions can change. LLM outputs, in both modes, are not guaranteed to be reproducible, and run-to-run variability was not measured.
- **Knowledge-base reproducibility:**
  - Two PDFs (C1, C6) are subscription-restricted. One (C5) is freely accessible but has no open redistribution licence. None of the three can be distributed with the package.
  - A different PDF or XML version changes the hashes and chunk counts.
  - The original manifest uses Windows paths, so use `--rebuild`.
  - The midterm code and index are not distributed.

## 9. Repository layout

```
medibot.py  ingest.py  literature.py  fetch_open_access.py  create_memory_for_llm.py
requirements.txt  requirements-eval.txt  .env.example  .gitignore
data/            SOURCES_original_pdfs.csv, manifest_reference.json, open_access/SOURCES.csv, README.md
scripts/         rebuild_open_access.py
evaluation/      test_chatbot.py, final_evaluation.py, phase2/, results/ (archived), outputs/ (new runs)
docs/figures/    architecture and result figures
ATTRIBUTION.md  LICENSING_AND_SUBMISSION_REVIEW.md  REPRODUCIBILITY.md
```

## Attribution and licensing

This project is adapted from the publicly available repository [pratiksinghds/medical-rag-chatbot](https://github.com/pratiksinghds/medical-rag-chatbot) by Pratik Singh (commit `d9de2ffcb6cb49ee3700c49ff5e43311877e6888`).

- **No software licence was identified** for that repository: GitHub reports no licence and there is no LICENSE file. It is therefore **not** described here as licensed open-source software, and **no licence is granted or assigned** to the inherited or adapted code in this repository.
- Attribution, and hosting in a private course repository, do not by themselves grant redistribution rights.
- The upstream-derived implementation segments identified in a line-level comparison were reimplemented in the submitted `medibot.py` to reduce redistribution concerns. This was **not** a clean-room rewrite, because the upstream code had been seen. Line-similarity figures do not establish legal clearance, no permission has been obtained from the upstream author, and residual licensing uncertainty remains. The remaining similarities are standard framework API usage, public function names, the `vectorstore/db_faiss` path, two short functional prompt phrases and the sources-panel label.
- The package is prepared for course assessment only. See [LICENSING_AND_SUBMISSION_REVIEW.md](LICENSING_AND_SUBMISSION_REVIEW.md) and [ATTRIBUTION.md](ATTRIBUTION.md).
- Clinical sources keep their own copyright and licences (see `data/`).

## AI assistance

The author used AI assistants (Claude, Anthropic; ChatGPT, OpenAI) for:
- software development assistance;
- evidence preparation;
- experimental analysis assistance;
- figure preparation;
- report planning, review and drafting;
- preparation of this submission package.

Qualitative observations marked as AI-assisted are preliminary and are not human, expert or clinical evaluations. The author is responsible for the content.
