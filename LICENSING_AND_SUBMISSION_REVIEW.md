# Licensing and Submission Review

Prepared 14 Dec 2026 for the ELG7113 source-code submission. This is not legal advice; the decision rests with the instructor and, where needed, the upstream author.

## 1. Blocking issue: upstream code has no licence

**Status (14 Dec 2026): reduced, not resolved.** The upstream-derived implementation segments identified by a line-level comparison were reimplemented in the submitted `medibot.py` (Option 4, approved by the author) to reduce redistribution concerns.
- This was not a clean-room rewrite.
- Line-similarity percentages do not establish legal clearance.
- No permission has been obtained from the upstream author.
- **Residual licensing uncertainty remains.** Notifying the instructor before upload is recommended.

- The upstream repository `pratiksinghds/medical-rag-chatbot` declares no licence. Without one, default copyright applies, and the author keeps the rights to reproduce, distribute and adapt the code.
- Public visibility on GitHub is not a licence. GitHub's Terms of Service allow viewing and forking on GitHub. They do not clearly allow redistributing a modified copy in another repository.
- Neither course submission nor attribution, by itself, creates permission to redistribute third-party code.
- Hosting in a private course repository limits exposure, but it is still redistribution to the course organization.
- No licence has been added to the package, and none is assigned to inherited code.

## 2. Files containing inherited or adapted upstream code

| File | Status |
|---|---|
| `medibot.py` | Originally adapted from upstream. In the submission version, the upstream-derived glue (groups A–F) was reimplemented. It still contains standard framework API usage, public function names, the `CUSTOM_PROMPT_TEMPLATE` identifier, two short functional prompt phrases and the "View Document Sources" label (see ATTRIBUTION §2) |
| `create_memory_for_llm.py` | **Upstream file rewritten**: little original text remains, but the file name and role are inherited |
| `requirements.txt`, `.env.example`, `.gitignore` | Derived from upstream configuration files; trivial content |
| `ingest.py` | Newly written; reuses the upstream ingestion approach (standard LangChain calls) |

## 3. Independently developed files

- **Modules and scripts:** `literature.py`, `fetch_open_access.py`, `scripts/rebuild_open_access.py`.
- **Evaluation:** `evaluation/test_chatbot.py`, `evaluation/final_evaluation.py`, `evaluation/phase2/*.py`.
- **Documentation:** `README.md`, `ATTRIBUTION.md`, `REPRODUCIBILITY.md`, this file, `data/README.md`, `evaluation/results/README.md`.
- **Data and evidence:** the `data/*` metadata, `docs/figures/*` and the archived results, including the LLM-generated answers recorded during evaluation.

## 4. Third-party content

| Content | Decision |
|---|---|
| 3 restricted PDFs (C1, C5, C6) | Not included |
| 3 CC PDFs (C2–C4) and 34 CC XML articles | Not included; re-downloadable from metadata. NC/ND licences make redistributing chunked text unsuitable |
| FAISS indexes (`index.pkl` holds the extracted text of all 40 sources) | Not included |
| Passage text in X1/X3 outputs | Removed from the submission copies |
| Python libraries | Not included (installed with pip) |

## 5. Recommended action before upload

1. Inform the instructor, through the course channel or by e-mail, of the approach: the upstream repository is unlicensed and fully attributed; its derived glue code was reimplemented; some short functional similarities remain. Ask whether the package is acceptable for the designated **private** course repository.
2. Optionally, ask the upstream author for written permission, or ask them to add a licence.
3. Record the answer in `GitHub_Submission_Remaining_Actions.md` before uploading.

## 6. Alternative submission approaches if the planned package is not authorized

| Option | Content | Trade-off |
|---|---|---|
| **A. Independent modules + integration instructions** | Submit only the independently developed files: `ingest.py`, `literature.py`, `fetch_open_access.py`, scripts, evaluation, documentation and metadata. Add an integration guide that tells the instructor to clone the upstream at commit `d9de2ff` themselves and apply the documented modifications | No upstream code is redistributed. The full app is not runnable from the submission alone, and `medibot.py` changes must be described rather than copied |
| **B. Patch against upstream** | Provide the independent modules plus a patch (`git diff d9de2ff -- medibot.py create_memory_for_llm.py`) to apply to a clone of the upstream | A unified diff still contains some upstream lines as context, so ask the instructor whether that is acceptable |
| **C. GitHub fork with added commits** | Fork the upstream on GitHub (allowed by GitHub ToS) and add this work as commits, then give the instructor access | Stays within GitHub's fork mechanism. A fork of a public repository is public, so the course-repository requirement may not be met |
| **D. Author permission** | Upstream author grants permission or adds a licence | Cleanest; depends on a reply before the deadline |
| **E. Private review copy** | Share the package directly with the instructor (Brightspace) instead of a repository | Only if the instructor allows a non-GitHub route |

**Chosen approach:** targeted reimplementation of the upstream-derived glue (approved by the author, 14 Dec 2026). The submission note should state it, together with the instructor notification (step 5.1). Options A–E remain available if the instructor asks for a different approach.
