# Reproducibility

Each item is marked **TESTED** (done on the author's machine), **TESTED (package)** (done on this submission package, 14 Dec 2026) or **UNTESTED**.

## 1. Tested environment

| Item | Value |
|---|---|
| OS | Windows 11 Home (x64), build 26300 |
| CPU | Intel64 Family 6 Model 186 (8 PyTorch threads), no GPU |
| Python | 3.11.9 |
| Key libraries | torch 2.15.0+cpu, sentence-transformers 6.2.0, transformers 5.22.1, faiss-cpu 1.15.1, streamlit 1.66.1, langchain 1.4.7 (core 1.7.3, community 0.4.2, classic 1.0.8, groq 1.1.3, huggingface 1.2.3, text-splitters 1.1.3), groq 0.37.1, pypdf 6.21.4, defusedxml 0.7.1, requests 2.34.2, urllib3 2.8.0, numpy 2.4.6, python-dotenv 1.2.4 |
| Dependency consistency | `pip check`: no broken requirements (TESTED). Every pinned version is available on PyPI, and torch 2.15.0+cpu cp311 wheels exist for Windows and Linux on the PyTorch CPU index (TESTED (package), 14 Dec 2026) |
| Linux / macOS | **UNTESTED**. Same commands; macOS uses `pip install torch==2.15.0` from PyPI |

## 2. Installation procedure

See README §5. It is the same procedure used to develop the system (TESTED on Windows). A clean installation from `requirements.txt` into a new virtual environment was **not** repeated for the package: the pins were taken from the working environment and checked for availability only.

## 3. Knowledge-base reconstruction

| Step | Status |
|---|---|
| `python scripts/rebuild_open_access.py`: 34 CC JATS-XML from Europe PMC, licence check, XML validation, hash comparison against `data/manifest_reference.json` | Script syntax and offline behaviour TESTED (package). A full download of all 34 articles was **not** run for the package, to avoid unnecessary load and network dependence. The original files were obtained with the same `fetch_open_access` functions (TESTED, 17–23 Nov 2026) |
| 6 PDFs obtained manually by DOI (`data/SOURCES_original_pdfs.csv`) | Manual step. C1 and C6 need institutional access |
| `python create_memory_for_llm.py --rebuild` | TESTED originally. The ingestion pipeline was smoke-tested on the package with a synthetic document in a temporary directory (TESTED (package)) |

**Expected original final snapshot**

| Item | Value |
|---|---|
| Documents | 40 (6 PDF + 34 XML) |
| Indexed units | 432 (PDF pages + XML sections) |
| Chunks / vectors | 2,619 |
| Original manifest SHA-256 (short) | `fe425af91958` |

The manifest hash depends on the Windows path strings and the JSON layout, so it is not expected to match on another machine; compare the per-file hashes and counts instead. A different PDF or XML version, or a different `pypdf` or text-splitter version, changes the counts. **Exact reproduction is not guaranteed.**

## 4. Index configuration

| Setting | Value |
|---|---|
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (384-d) |
| FAISS index | `IndexFlatL2` |
| Chunking | `RecursiveCharacterTextSplitter`, 1000 characters, 150 overlap |
| PDF unit | Page (PyPDFLoader) |
| XML unit | Abstract plus each top-level body section; back-matter sections skipped |
| Incremental rule | New files are appended; any changed or removed file triggers a full rebuild |

## 5. Model and prompt parameters

| Setting | Value |
|---|---|
| LLM | Groq `qwen/qwen3.8-27b` (`GROQ_MODEL`) |
| Temperature | 0 in code. langchain-groq sends 1e-8, as recorded in the X3 log |
| Max tokens | 900 (`GROQ_MAX_TOKENS`) |
| Prompts | Domain safety prompt (local) and extended variant (hybrid) in `medibot.py`. Exact fallback: "Not found in the provided sources." |
| Local retrieval | MMR k = 10, fetch_k = 30, methods filter, ≤ 2 passages per source, 5 passages |
| Hybrid retrieval | ≤ 6 Europe PMC queries, ≤ 200 records, top 20 abstracts + 20 local chunks (k = 20, fetch_k = 60), pooled MMR, cap, 5 passages |

## 6. Evaluation commands

Run from the repository root after building the index. All outputs go to `evaluation/outputs/`.

| Command | API calls | Status |
|---|---|---|
| `python evaluation/test_chatbot.py [--live]` | Groq (+ Europe PMC with `--live`) | Overwrite guard TESTED (package); not re-run (no paid calls) |
| `python evaluation/final_evaluation.py` | Groq + Europe PMC | Not re-run |
| `python evaluation/phase2/X1_Retrieval_Comparison.py` | None | Not re-run on the package. Needs the final index; the midterm index is not distributed |
| `python evaluation/phase2/X2_Retrieval_Timing.py` | None | Not re-run on the package (same index note) |
| `python evaluation/phase2/X3_Missing_Questions.py` | Groq + Europe PMC | Not re-run |
| `python evaluation/phase2/X1_X2_Figures.py` | None | TESTED (package): regenerates the figures from the archived results |

## 7. Known limitations

1. **Missing midterm code.** The midterm application (2 Nov 2026) was not preserved as a separate snapshot. The midterm index exists only in the original project and is not distributed because it contains restricted text. The midterm results are historical: they cannot be re-run, and `evaluation/test_chatbot.py` runs the *final* code.
2. **Historical vs reproducible experiments.**
   - Final evaluation, X3: depend on Groq and Europe PMC; outputs will differ.
   - X1, X2: retrieval-only; the retrieval process did not involve LLM generation, so the passages depend only on the index and the libraries. The timings depend on hardware.
3. **External services.** Europe PMC content and ranking change over time. Groq model availability, hosting and rate limits can change, and LLM outputs are not bit-reproducible. Run-to-run variability was not measured.
4. **Application versions.**
   - The *original evaluated version* of `medibot.py` (SHA-256 `58d747ad674a1d462b2c48485dbae9afe8305a8761fc811589412cd7a164713f`) is the version used in X1–X3. It is also the 1 Dec version plus a later answer-origin labelling fix.
   - The *submitted version* (SHA-256 `e93664b9f0ae98bbb239c6066bbc736450719130fe3327aee27a113f64c028ef`) reimplements the upstream-derived glue code (chat history, Groq initialization, helpers, error handling, source captions, reasoning-tag removal). **It was not used in any historical experiment.**
   - **Passed offline regression checks** (TESTED (package), 238 checks; the detailed results are in `Functional_Equivalence_Test_Results.csv`, a review file kept outside the repository):
     - identical prompt strings, fallback, model configuration and retrieval, ranking and chunking constants;
     - identical local retrieval, passage order, metadata, source counts and full prompt context for all 14 historical questions on the final index;
     - identical hybrid pooling, ranking, MMR selection, attribution and failure fallbacks with mock literature inputs;
     - identical mocked UI behaviour, except the reworded 503 and general-error notices.
   - **Unverified:** end-to-end LLM answer equivalence, live hybrid behaviour with real Europe PMC results, and runtime performance.
5. **Restricted sources.** C1 and C6 need institutional access; C5 is free to read but not openly licensed.
6. **Windows paths.** The manifest keys use `\`. On Linux/macOS always use `--rebuild`.
