# Archived evaluation results (submission copies)

These files are copies of the original project evidence. **Do not write new results here**: the scripts write to `evaluation/outputs/` and refuse to touch this folder.

| Folder / file | Origin | Changes in the submission copy |
|---|---|---|
| `midterm/chatbot_test_results.csv` | Midterm tests, 2 Nov 2026 (midterm code, 6-PDF index, 1,124 chunks) | None |
| `intermediate/chatbot_test_results_expanded_kb.csv` | 17 Nov 2026 local test (37 docs, 2,812 chunks before back-matter filtering) | None |
| `final/FINAL_EVALUATION_RESULTS.csv`, `final/final_evaluation_log.txt` | Final Local-vs-Hybrid evaluation, 1 Dec 2026, manifest `fe425af91958` | None |
| `phase2/X1_Question_Level_Results.csv` | X1 retrieval comparison, 14 Dec 2026 | None |
| `phase2/X1_Retrieved_Passages_metadata.csv` | X1 retrieved passages | **`passage_preview` column removed** (source text) |
| `phase2/X2_*` | X2 timing, 14 Dec 2026 | None |
| `phase2/X3_Missing_Questions_Results.csv`, `phase2/X3_console_output.txt` | X3 functional evaluation, 14 Dec 2026 | None |
| `phase2/X3_Source_Evidence_metadata.csv` | X3 sources | **`passage_text` column removed** |
| `phase2/X3_Full_Answer_Log_sanitized.txt` | X3 full log | **Passage text lines removed**; questions, answers and source headers kept |

**Kept unchanged:** failures, regressions and refusals. These include midterm Q3 PARTIAL, final Hybrid E2, and X3 Q3 Local.

**Generated answers.** These are LLM outputs from the evaluated runs. They paraphrase the retrieved sources and are kept as experimental results.

**AI-assisted annotations.** These are not human, expert or clinical evaluations:
- the "Manual source check" notes and the Q3 "PARTIAL" content caveat in the midterm file (an AI-assisted spot check against the cited pages);
- `source_relevance (reviewer reading)` and `observed_limitations / notes` in `FINAL_EVALUATION_RESULTS.csv`. The E2 hybrid note, which says live reviews "displaced the planning passages", is a preliminary reading. In the record, three of the five passages came from the curated RARP documents, and the final report treats the cause of the refusal as not established. The note is kept unchanged as recorded.

**Automatic labels.** The midterm Pass/Fail labels came from the automatic rule in `test_chatbot.py`:
- a non-fallback answer with at least 3 of 5 passages from the expected documents; or
- for refusal tests, the exact fallback sentence.
