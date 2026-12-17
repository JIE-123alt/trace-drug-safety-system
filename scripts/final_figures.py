"""Figures for the dissertation results chapter, from the frozen tables in
results/final_2026-12-17 (no data/processed needed).

    python scripts/final_figures.py results/final_2026-12-17
"""
import json, math, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path(sys.argv[1])
OUT = R / "figures"
OUT.mkdir(exist_ok=True)
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# Figure F1: top-20 shortlist coverage, EB05 (same filters) vs the frozen primary, per split
splits = [("Validation EU 2020\n(875 harms)", "learned_validation_2018-12-31_2020-12-31_pt_h2"),
          ("Test 1 EU 2022\n(864 harms)", "learned_test_2020-12-31_2022-12-31_pt_h2"),
          ("Test 2 PRAC 2026\n(19 harms)", "learned_test_2023-12-31_postcutoff_2026-03-31_pi_update"),
          ("Test 2 PRAC 2026 +\nassessment (58)", "learned_test_2023-12-31_postcutoff_2026-03-31_pi_update+assessment")]
rows = []
for label, folder in splits:
    t = pd.read_csv(R / folder / "two_lane_shortlists.csv")
    eb = t[(t["score"] == "eb05") & (t["removed"] == "non-reaction + indication")
           & (t.get("class_lane", 0) == 0)].iloc[0]
    pr = t[t["primary"]].iloc[0]
    rows.append((label, int(eb["in_list"]), int(pr["in_list"]), int(pr["positives"])))
fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=200)
w = 0.36
for i, (label, eb, pr, n) in enumerate(rows):
    for off, k, col in ((-w / 2 - 0.01, eb, BLUE), (w / 2 + 0.01, pr, ORANGE)):
        lo, hi = wilson(k, n)
        ax.bar(i + off, k / n, w, color=col, zorder=2)
        ax.errorbar(i + off, k / n, yerr=[[k / n - lo], [hi - k / n]], color=INK2, lw=1, capsize=2, zorder=3)
        ax.text(i + off, hi + 0.012, f"{k}/{n}", ha="center", va="bottom", fontsize=7, color=INK)
ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=7.5)
ax.set_ylabel("Share of later-labelled harms\nin their drug's top 20")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.grid(axis="y", color=GRID, zorder=0)
ax.set_ylim(0, 0.62)
ax.legend(handles=[matplotlib.patches.Patch(color=BLUE, label="EB05 top 20"),
                   matplotlib.patches.Patch(color=ORANGE, label="TRACE primary shortlist (learned + 3-slot new-kind lane)")],
          frameon=False, fontsize=7, loc="upper left")
fig.text(0.01, 0.005, "Both lists with non-reaction and indication terms removed. Bars: 95% Wilson intervals.",
         fontsize=6.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(OUT / "F1_shortlist_coverage.png")

# Figure F2: AUROC with drug-cluster bootstrap intervals, 30-drug local-model run
u = json.loads((R / "learned_validation_2018-12-31_2020-12-31_pt_h2/agent_qwen3_sample30/uncertainty.json").read_text())
names = {"learned": "Learned ranker", "agent_no_data": "qwen3:4b, no evidence", "agent_full": "qwen3:4b, with evidence",
         "eb05": "EB05"}
order = ["learned", "agent_no_data", "agent_full", "eb05"]
fig, ax = plt.subplots(figsize=(5.6, 2.4), dpi=200)
for i, k in enumerate(order):
    p, (lo, hi) = u["auroc"][k]["point"], u["auroc"][k]["ci95"]
    y = len(order) - 1 - i
    ax.plot([lo, hi], [y, y], color=INK2, lw=1.5)
    ax.plot(p, y, "o", color=BLUE, ms=7, mec="white", mew=1.5, zorder=3)
    ax.text(hi + 0.012, y, f"{p:.2f} ({lo:.2f}-{hi:.2f})", va="center", fontsize=7, color=INK)
ax.axvline(0.5, color=INK2, lw=1, ls=(0, (3, 3)))
ax.set_ylim(-0.6, len(order) - 0.3)
ax.text(0.505, len(order) - 0.55, "chance", ha="left", fontsize=6.5, color=INK2)
ax.set_yticks(range(len(order)), [names[k] for k in reversed(order)])
ax.set_xlim(0.3, 0.95)
ax.set_xlabel("AUROC on the same 591 shortlisted pairs (30 harms, 30 drugs)")
ax.grid(axis="x", color=GRID, zorder=0)
fig.tight_layout()
fig.savefig(OUT / "F2_agent_auroc_ci.png")

# Figure F3: reliability of the local model's stated confidence
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9), dpi=200, sharey=True)
for ax, (mode, title) in zip(axes, [("full", "With evidence (ECE 0.33)"), ("no_data", "No evidence (ECE 0.43)")]):
    t = pd.read_csv(R / f"learned_validation_2018-12-31_2020-12-31_pt_h2/agent_qwen3_sample30/reliability_{mode}.csv")
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=(0, (3, 3)))
    ax.plot(t["mean_confidence"], t["observed_rate"], "-", color=BLUE, lw=2, zorder=2)
    ax.scatter(t["mean_confidence"], t["observed_rate"], s=12 + 80 * t["n"] / t["n"].max(), color=BLUE,
               edgecolor="white", linewidth=1, zorder=3)
    ax.axhline(0.0508, color=ORANGE, lw=1)
    ax.set_title(title, fontsize=8, color=INK)
    ax.set_xlabel("Stated confidence (bin mean)")
    ax.grid(color=GRID)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
axes[0].set_ylabel("Observed share later labelled")
axes[0].text(0.98, 0.075, "base rate 5.1%", ha="right", fontsize=6.5, color=ORANGE)
fig.text(0.01, 0.005, "Dot size = pairs in the bin; abstained pairs excluded. Dashed line = perfect calibration.",
         fontsize=6.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "F3_agent_reliability.png")
print("written", sorted(p.name for p in OUT.iterdir()))
