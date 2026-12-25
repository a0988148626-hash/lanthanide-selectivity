"""Figures for the evaluation manuscript.

Run from research_ree:  .venv/Scripts/python -E -P -X utf8 scripts/figures.py
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
from pilot import select_ligands  # noqa: E402

train = select_ligands()
y = np.array([l["v"]["Lu"] - l["v"]["La"] for l in train if "La" in l["v"] and "Lu" in l["v"]])
ext = list(csv.DictReader(open("results/external_predictions.csv", encoding="utf-8")))
obs = np.array([float(r["observed"]) for r in ext])
print(f"training La-Lu: n {len(y)}, min {y.min():.2f}, max {y.max():.2f}, median {np.median(y):.2f}, "
      f"below 0: {(y < 0).sum()}, below -1: {(y < -1).sum()}")

Path("manuscript").mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9})
main = [r for r in csv.DictReader(open("results/main_predictions.csv", encoding="utf-8")) if r["pair"] == "La-Lu"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), sharex=True, sharey=True)
cluster = [r for r in main if r["split"] == "cluster"]
ax[0].scatter([float(r["observed"]) for r in cluster], [float(r["F"]) for r in cluster], s=12, alpha=0.6, color="#2b6cb0")
ax[0].set_title("(a) SRD 46, similarity-cluster split")
ax[1].errorbar(obs, [float(r["F"]) for r in ext], yerr=float(ext[0]["F_halfwidth"]), fmt="o", ms=4, color="#c05621", lw=0.8)
ax[1].set_title("(b) Ligands reported after SRD 46")
for a in ax:
    a.plot([-7.5, 7.5], [-7.5, 7.5], color="0.5", lw=0.8, ls="--")
    a.set_xlabel("measured log K(Lu) - log K(La)")
ax[0].set_ylabel("predicted (model F)")
fig.tight_layout()
fig.savefig("manuscript/fig1_parity.png", dpi=300)

# external ligands one per row (named), training histogram below on the same axis
order = np.argsort(obs)
names = [ext[i]["name"] for i in order]
fig, (top, bot) = plt.subplots(2, 1, figsize=(5.8, 4.6), sharex=True,
                               gridspec_kw={"height_ratios": [1, 1.25]})
rows = np.arange(len(obs))[::-1]
top.hlines(rows, -7.5, obs[order], color="0.8", lw=0.6)
top.plot(obs[order], rows, "o", ms=6, color="#c05621")
for x, row in zip(obs[order], rows):
    right = -1 < x < 0  # keep this label clear of the zero line
    top.annotate(f"{x:+.2f}".replace("-", "\u2212"), (x, row), xytext=(-6 if right else 6, 0), textcoords="offset points",
                 va="center", ha="right" if right else "left", fontsize=8)
top.set_yticks(rows, names)
top.set_ylim(-0.6, len(obs) - 0.4)
top.set_title(f"(a) Ligands reported after SRD 46 (n = {len(obs)})", loc="left", fontsize=9)

counts = bot.hist(y, np.arange(-7.5, 7.51, 0.5), color="#2b6cb0", edgecolor="white", linewidth=0.6)[0]
bot.set_ylim(0, counts.max() * 1.15)
bot.set_ylabel("number of ligands")
bot.set_title(f"(b) SRD 46 training ligands (n = {len(y)})", loc="left", fontsize=9)
bot.text(-7.2, counts.max() * 0.62, f"only {(y < 0).sum()} of {len(y)} below 0\n{(y < -1).sum()} below \u22121", fontsize=8)
bot.set_xlabel("\u0394(La\u2013Lu) = log K(Lu) \u2212 log K(La)")
for a, label_y in ((top, None), (bot, 0.9)):
    a.set_xlim(-7.5, 7.5)
    a.axvspan(-7.5, 0, color="#c05621", alpha=0.07, lw=0, zorder=0)
    a.axvline(0, color="0.3", lw=0.9, ls="--")
    a.spines[["top", "right"]].set_visible(False)
    if label_y:
        a.text(-0.2, counts.max() * label_y, "\u2190 favours La", ha="right", fontsize=8.5, color="#8a3c15")
        a.text(7.4, counts.max() * label_y, "favours Lu \u2192", ha="right", fontsize=8.5, color="#1f4e80")
fig.tight_layout()
fig.savefig("manuscript/fig2_distribution.png", dpi=300)
