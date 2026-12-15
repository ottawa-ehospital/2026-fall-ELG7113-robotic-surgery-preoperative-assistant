# Attribution

## 1. Upstream repository

| Item | Value |
|---|---|
| Repository | https://github.com/pratiksinghds/medical-rag-chatbot |
| Author | Pratik Singh (GitHub: pratiksinghds) |
| Base commit | `d9de2ffcb6cb49ee3700c49ff5e43311877e6888`, 8 Oct 2026, "Complete README setup steps and explain how it works" (the latest upstream commit when checked on 14 Dec 2026) |
| Licence status | **No licence identified.** The GitHub API `license` field is `null`, there is no LICENSE file, and the README has no licence statement (checked 14 Dec 2026) |
| Upstream files | `medibot.py`, `create_memory_for_llm.py`, `connect_memory_with_llm.py`, `requirements.txt`, `.env.example`, `.gitignore`, `README.md`, `.vscode/settings.json`, a screenshot, and a FAISS index of a general medical encyclopedia |

## 2. Inherited design and remaining similarities

In the **original evaluated version** of `medibot.py` (SHA-256 `58d747ad674a1d46…`), the following upstream-derived code was present:
- the Streamlit chat loop with session-state history;
- the cached `get_vectorstore()` pattern and the FAISS persistence location `vectorstore/db_faiss`;
- the embedding model choice `sentence-transformers/all-MiniLM-L6-v2`;
- the `set_custom_prompt` / `load_llm` structure, using Groq through `langchain-groq` with the `GROQ_MODEL` default `qwen/qwen3.8-27b`;
- `<think>`-block stripping;
- the 429/503 error messages;
- the idea of a sources expander with a short text snippet.

**Submission version** (SHA-256 `e93664b9f0ae98bb…`, 14 Dec 2026):
- **Reimplemented from functional requirements, with new structure and code:** the chat history, Groq initialization, index and prompt helpers, error handling, source-caption formatting and reasoning-tag removal (groups A–F of the upstream comparison).
- **Retained, with provenance stated here:**
  - standard framework API usage (`load_dotenv()`, `@st.cache_resource`, `st.chat_message(...).markdown(...)`, `FAISS.load_local`/`save_local`/`from_documents`);
  - the public function names `get_vectorstore`, `load_llm`, `get_embedding_model` and `main`, which the evaluation scripts use;
  - the identifier `CUSTOM_PROMPT_TEMPLATE`, the `vectorstore/db_faiss` path and the environment-variable names `GROQ_MODEL` / `GROQ_API_KEY` with the default model id;
  - two short functional prompt phrases derived from the upstream prompt ("Start the answer directly" and the instruction not to include small talk). They are part of the tested prompts and were kept unchanged;
  - the sources-panel label "📚 View Document Sources".
- This was not a clean-room rewrite. The overall application design (Streamlit chat front end, FAISS retrieval, Groq LLM) originates from the upstream project, which remains fully credited.

## 3. File classification

| File | Classification | Notes |
|---|---|---|
| `medibot.py` | **Adapted upstream file; upstream-derived glue reimplemented** | Originally adapted from the upstream skeleton (+517/−55 lines against `d9de2ff`). In the submission version, the upstream-derived segments were reimplemented; the remaining similarities are listed in §2 |
| `create_memory_for_llm.py` | **Upstream file, rewritten** | Now a 15-line command-line wrapper around `ingest.build_or_update()`. The file name and role come from upstream |
| `ingest.py` | New module (ingestion approach derived from upstream) | Developed in this project. It keeps the upstream ingestion approach (PyPDFLoader, FAISS `from_documents`, the same embedding model) and adds JATS-XML, the manifest, incremental append and the back-matter filter |
| `literature.py` | **Newly developed** | Hybrid Europe PMC/PubMed retrieval |
| `fetch_open_access.py` | **Newly developed** | Open-access JATS-XML acquisition |
| `scripts/rebuild_open_access.py` | **Newly developed** (submission package) | Reuses `fetch_open_access` helpers |
| `evaluation/*.py`, `evaluation/phase2/*.py` | **Newly developed** | Submission copies adjusted for paths and overwrite protection |
| `requirements.txt` | Derived from the upstream file | Extended and pinned |
| `.env.example`, `.gitignore` | Derived from the upstream files | Extended |
| `README.md`, `ATTRIBUTION.md`, `REPRODUCIBILITY.md`, `LICENSING_AND_SUBMISSION_REVIEW.md`, `data/*` metadata, `docs/figures/*` | **Newly written** | — |
| `connect_memory_with_llm.py` (upstream) | **Excluded** | Legacy Gemini console script. It is not used by the application and needs `langchain-google-genai`, which is not installed |

## 4. Original project contributions

- **Knowledge base:** 40 curated documents (6 PDFs + 34 CC open-access articles), with topic tags and provenance.
- **Ingestion:** incremental PDF and JATS-XML indexing; section-level XML documents; back-matter filter; 1000/150 chunking; SHA-256 manifest.
- **Retrieval:** MMR, a methods-section filter, and a per-source cap.
- **Hybrid literature retrieval:**
  - query planning with synonyms and progressive broadening;
  - deduplication by DOI, PMID, PMCID and title;
  - evidence typing and ranking;
  - pooled MMR;
  - graceful fallback.
- **Safety prompting:** context-only answers, an exact fallback sentence, no patient-specific doses; temperature 0 and 900 tokens.
- **Source attribution:** expanded attribution and answer-origin labels.
- **Optional features:** open-access auto-add and PDF upload.
- **Evaluation:** midterm, final, and X1–X3 evaluation design, scripts and results.

## 5. Third-party dependencies (not redistributed; installed with pip)

| Package | Version | Usual licence (as published by the project; verify before quoting) |
|---|---|---|
| streamlit | 1.66.1 | Apache-2.0 |
| langchain, langchain-core, langchain-community, langchain-classic, langchain-groq, langchain-huggingface, langchain-text-splitters | 1.4.7 / 1.7.3 / 0.4.2 / 1.0.8 / 1.1.3 / 1.2.3 / 1.1.3 | MIT |
| groq | 0.37.1 | Apache-2.0 |
| sentence-transformers, transformers | 6.2.0 / 5.22.1 | Apache-2.0 |
| torch (CPU) | 2.15.0 | BSD-style |
| faiss-cpu | 1.15.1 | MIT |
| pypdf | 6.21.4 | BSD-3-Clause |
| defusedxml | 0.7.1 | PSF |
| requests, urllib3 | 2.34.2 / 2.8.0 | Apache-2.0 / MIT |
| numpy | 2.4.6 | BSD-3-Clause |
| python-dotenv | 1.2.4 | BSD-3-Clause |
| matplotlib (optional, figures) | 3.11.2 | Matplotlib licence (PSF-based) |

## 6. Models, services and data

| Item | Use | Terms |
|---|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` (Hugging Face) | Embeddings; downloaded on first run | Apache-2.0 (model card) |
| Groq API, `qwen/qwen3.8-27b` | Answer generation | Each user supplies their own key; subject to Groq terms and rate limits |
| Europe PMC REST API | Live search and open-access full text | Free public API. Cite Rosonovski et al., *Nucleic Acids Res.* 52(D1), 2024 |
| 6 curated PDFs | Knowledge base | Publisher copyright or CC licences per document. **Not distributed**; see `data/SOURCES_original_pdfs.csv` |
| 34 open-access articles | Knowledge base | CC BY (18), CC BY-NC (7), CC BY-NC-ND (9), per Europe PMC metadata. **Not distributed**; re-downloadable |
