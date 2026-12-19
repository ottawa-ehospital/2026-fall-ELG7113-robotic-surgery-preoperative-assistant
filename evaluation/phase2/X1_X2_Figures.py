"""Publication figures and tables for X1/X2, drawn only from the measured CSVs.
Outputs (PNG 300 dpi + SVG): figures/Fig_X1_expected_source_matches, Fig_X1_distinct_sources,
Fig_X2_warm_retrieval_box, Fig_X2_per_question, Fig_Latency_decomposition;
tables/Table_X1_summary.md, tables/Table_X2_summary.md
"""
import csv
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Submission copy: reads the archived results, writes figures/tables to evaluation/outputs/phase2_figures/.
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(_HERE))
D = os.path.join(ROOT, "evaluation", "results", "phase2")
_O = os.path.join(ROOT, "evaluation", "outputs", "phase2_figures")
FIG = os.path.join(_O, "figures"); TAB = os.path.join(_O, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
MID, FIN = "Midterm (6 PDFs)", "Final (40 docs)"
C_MID, C_ORIG, C_TOP, C_UNC = "#8A99AD", "#0A1F3C", "#009EA0", "#D5DEE8"


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png")); fig.savefig(os.path.join(FIG, name + ".svg")); plt.close(fig)


q = list(csv.DictReader(open(os.path.join(D, "X1_Question_Level_Results.csv"), encoding="utf-8-sig")))
get = {(r["question_id"], r["index_version"]): r for r in q}
SC = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q8"]
num = lambda x: int(x) if str(x).isdigit() else 0

# Fig X1a: expected-source matches (midterm vs final, final split by category)
fig, ax = plt.subplots(figsize=(6.8, 3.0))
x = range(len(SC)); w = 0.36
for i, qid in enumerate(SC):
    m, f = get[(qid, MID)], get[(qid, FIN)]
    ax.bar(i - w / 2, num(m["original_expected_match_count"]), w, color=C_MID, edgecolor="white")
    ax.bar(i - w / 2, num(m["unclassified_count"]), w, bottom=num(m["original_expected_match_count"]), color=C_UNC, edgecolor="white")
    o, t, u = num(f["original_expected_match_count"]), num(f["topic_tagged_new_count"]), num(f["unclassified_count"])
    ax.bar(i + w / 2, o, w, color=C_ORIG, edgecolor="white")
    ax.bar(i + w / 2, t, w, bottom=o, color=C_TOP, edgecolor="white")
    ax.bar(i + w / 2, u, w, bottom=o + t, color=C_UNC, edgecolor="white")
    ax.text(i - w / 2, int(m["passages_retrieved"]) + 0.08, m["passages_retrieved"], ha="center", fontsize=7, color="#555")
    ax.text(i + w / 2, int(f["passages_retrieved"]) + 0.08, f["passages_retrieved"], ha="center", fontsize=7, color="#555")
ax.set_xticks(list(x)); ax.set_xticklabels([s + ("*" if s == "Q8" else "") for s in SC])
ax.set_ylabel("Passages (of 5)"); ax.set_ylim(0, 5.8)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=C_MID, label="Midterm index: original expected source"),
                   Patch(color=C_ORIG, label="Final index: original expected source"),
                   Patch(color=C_TOP, label="Final index: topic-tagged new article"),
                   Patch(color=C_UNC, label="Unclassified (not assessed)")], fontsize=7, frameon=False, loc="upper center",
          ncol=2, bbox_to_anchor=(0.5, 1.28))
fig.text(0.01, -0.08, "Left bar = midterm index, right bar = final index; numbers above bars = passages retrieved.\n*Q8 expected set defined in X1 (RARP documents). Identical final local retrieval pipeline on both indexes; no LLM.", fontsize=7, color="#555")
save(fig, "Fig_X1_expected_source_matches")

# Fig X1b: distinct sources (in-scope incl. E3)
ALLQ = SC + ["E3"]
fig, ax = plt.subplots(figsize=(6.0, 2.6))
for i, qid in enumerate(ALLQ):
    ax.bar(i - w / 2, int(get[(qid, MID)]["distinct_sources"]), w, color=C_MID)
    ax.bar(i + w / 2, int(get[(qid, FIN)]["distinct_sources"]), w, color=C_ORIG)
ax.set_xticks(range(len(ALLQ))); ax.set_xticklabels(ALLQ); ax.set_ylabel("Distinct sources in top-5")
ax.legend(handles=[Patch(color=C_MID, label="Midterm index"), Patch(color=C_ORIG, label="Final index")], frameon=False, fontsize=7)
e3m, e3f = get[("E3", MID)]["thyroid_related_count"], get[("E3", FIN)]["thyroid_related_count"]
ax.set_title(f"E3 thyroid-related passages: midterm {e3m} · final {e3f}", fontsize=8, color="#555")
save(fig, "Fig_X1_distinct_sources")

# Table X1
with open(os.path.join(TAB, "Table_X1_summary.md"), "w", encoding="utf-8") as f:
    f.write("| Question | Category | Index | Passages | Original expected (count / rate@5 / rate over retrieved) | Topic-tagged new | Unclassified | Distinct sources | Retrieval ms |\n|---|---|---|---|---|---|---|---|---|\n")
    for qid in SC + ["E3", "Q6", "Q7"]:
        for idx in (MID, FIN):
            r = get[(qid, idx)]
            n = int(r["passages_retrieved"])
            if str(r["original_expected_match_count"]).isdigit():
                o = int(r["original_expected_match_count"])
                orig = f"{o} / {o/5:.2f} / {o/n:.2f}"
            else:
                orig = r["original_expected_match_count"]
            extra = r["topic_tagged_new_count"] if qid != "E3" else f"thyroid-related: {r['thyroid_related_count']}"
            f.write(f"| {qid} | {r['category']} | {idx} | {n} | {orig} | {extra} | {r['unclassified_count']} | {r['distinct_sources']} | {float(r['retrieval_time_s'])*1000:.0f} |\n")

# X2
raw = list(csv.DictReader(open(os.path.join(D, "X2_Raw_Timing_Results.csv"))))
wr = {idx: [float(r["seconds"]) * 1000 for r in raw if r["stage"] == "warm_retrieval" and r["index_version"] == idx] for idx in (MID, FIN)}
qe = {idx: [float(r["seconds"]) * 1000 for r in raw if r["stage"] == "query_embedding" and r["index_version"] == idx] for idx in (MID, FIN)}
fig, ax = plt.subplots(figsize=(4.6, 2.8))
bp = ax.boxplot([qe[MID], qe[FIN], wr[MID], wr[FIN]], patch_artist=True, widths=0.55, showfliers=True,
                flierprops={"markersize": 2.5, "markerfacecolor": "#999", "markeredgecolor": "#999"})
for patch, col in zip(bp["boxes"], [C_MID, C_ORIG, C_MID, C_ORIG]):
    patch.set_facecolor(col); patch.set_alpha(0.85)
for med in bp["medians"]:
    med.set_color("#F0B429")
ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(["Query emb.\nmidterm", "Query emb.\nfinal", "Retrieval\nmidterm", "Retrieval\nfinal"], fontsize=7.5)
ax.set_ylabel("Time (ms)"); ax.set_title("Warm local timing, 9 questions × 10 repetitions per index", fontsize=8, color="#555")
save(fig, "Fig_X2_warm_retrieval_box")

summ = list(csv.DictReader(open(os.path.join(D, "X2_Timing_Summary.csv"))))
QS = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8", "E3"]
fig, ax = plt.subplots(figsize=(6.4, 2.6))
for j, (idx, col) in enumerate(((MID, C_MID), (FIN, C_ORIG))):
    rows = {r["question_id"]: r for r in summ if r["stage"] == "warm_retrieval" and r["index_version"] == idx}
    ax.errorbar([i + (j - 0.5) * 0.25 for i in range(len(QS))], [float(rows[qq]["mean_ms"]) for qq in QS],
                yerr=[float(rows[qq]["sd_ms"]) for qq in QS], fmt="o", color=col, capsize=2, markersize=4, label=idx)
ax.set_xticks(range(len(QS))); ax.set_xticklabels(QS); ax.set_ylabel("Warm retrieval (ms), mean ± SD")
ax.legend(frameon=False, fontsize=7); save(fig, "Fig_X2_per_question")

# latency decomposition (log scale): measured values from X2, final evaluation CSV and X3
fe = list(csv.DictReader(open(os.path.join(ROOT, "evaluation", "results", "final", "FINAL_EVALUATION_RESULTS.csv"), encoding="utf-8-sig")))
x3 = list(csv.DictReader(open(os.path.join(D, "X3_Missing_Questions_Results.csv"), encoding="utf-8-sig")))
loc_warm = [float(r["latency_s"]) for r in fe if r["mode"] == "Local KB only" and r["id"] != "E1"] + \
           [float(r["latency_s"]) for r in x3 if r["mode"] == "Local" and r["question_id"] != "Q1"]
hyb = [float(r["latency_s"]) for r in fe if r["mode"] == "Hybrid"] + [float(r["latency_s"]) for r in x3 if r["mode"] == "Hybrid"]
emb_init = next(float(r["seconds"]) for r in raw if r["stage"] == "embedding_init")
labels = ["Warm retrieval\n(X2, final)", "Embedding model\ninitialisation (X2)", "Local answer, warm\n(final eval + X3)", "Hybrid answer\n(final eval + X3)"]
vals = [[v / 1000 for v in wr[FIN]], [emb_init], loc_warm, hyb]
fig, ax = plt.subplots(figsize=(6.0, 2.8))
for i, v in enumerate(vals):
    ax.scatter([i] * len(v), v, s=10, color=[C_TOP, C_MID, C_ORIG, "#D98A0B"][i], alpha=0.7)
    ax.plot([i - 0.2, i + 0.2], [st.median(v)] * 2, color="black", lw=1)
ax.set_yscale("log"); ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=7.5); ax.set_ylabel("Seconds (log scale)")
ax.set_title("Each dot = one measured run; line = median. Different stages, not additive.", fontsize=7.5, color="#555")
save(fig, "Fig_Latency_decomposition")

with open(os.path.join(TAB, "Table_X2_summary.md"), "w", encoding="utf-8") as f:
    f.write("| Stage | Index | n | Mean (ms) | Median (ms) | SD (ms) | Min (ms) | Max (ms) |\n|---|---|---|---|---|---|---|---|\n")
    for r in summ:
        if r["question_id"] in ("-", "ALL"):
            f.write(f"| {r['stage']} | {r['index_version']} | {r['n']} | {r['mean_ms']} | {r['median_ms']} | {r['sd_ms']} | {r['min_ms']} | {r['max_ms']} |\n")
    f.write(f"\nEnd-to-end (includes Groq; hybrid also Europe PMC), seconds: Local warm n={len(loc_warm)} median {st.median(loc_warm):.1f} "
            f"range {min(loc_warm):.1f}–{max(loc_warm):.1f}; Hybrid n={len(hyb)} median {st.median(hyb):.1f} range {min(hyb):.1f}–{max(hyb):.1f}. "
            "Local cold-start runs (final E1 18.8 s; X3 Q1 60.4 s) excluded from 'warm'.\n")
print("figures and tables written")
