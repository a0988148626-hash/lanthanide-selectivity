"""POST HOC: ratio-type LFER (logK_j = b * logK_i, as in Solov'ev & Varnek 2020, refitted here) vs our models on La-Lu.

Run from research_ree:  .venv/Scripts/python -E -P -X utf8 scripts/posthoc_lfer.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold

sys.path.append(str(Path(__file__).resolve().parent))
from pilot import featurize, select_ligands  # noqa: E402

ligs = select_ligands()
_, sim = featurize(ligs)
splits = {"ligand": np.array([l["group"] for l in ligs]), "cluster": connected_components(sim >= 0.6, directed=False)[1]}
get = lambda m: np.array([l["v"].get(m, np.nan) for l in ligs])
La, Nd, Lu = get("La"), get("Nd"), get("Lu")
obs = Lu - La
index = {l["id"]: i for i, l in enumerate(ligs)}
ours = {}
for r in csv.DictReader(open("results/main_predictions.csv", encoding="utf-8")):
    if r["pair"] == "La-Lu":
        for m in ("F", "M1F"):
            ours.setdefault((r["split"], m), np.full(len(ligs), np.nan))[index[r["ligand_id"]]] = float(r[m])

keep = ~np.isnan(obs) & ~np.isnan(Nd)
rng = np.random.default_rng(0)
for split, groups in splits.items():
    pred = {"ratio_La": np.zeros(len(ligs)), "ratio_Nd": np.zeros(len(ligs))}
    for seed in range(3):
        for train, test in GroupKFold(10, shuffle=True, random_state=seed).split(sim, groups=groups):
            for name, x in (("ratio_La", La), ("ratio_Nd", Nd)):
                tr = train[~np.isnan(x[train]) & ~np.isnan(Lu[train])]
                # least absolute deviation through the origin = weighted median of Lu/x
                ratio, weight = Lu[tr] / x[tr], np.abs(x[tr])
                order = np.argsort(ratio)
                b = ratio[order][np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)]
                pred[name][test] += (b * x[test] - La[test]) / 3
    pred.update({m: ours[split, m] for m in ("F", "M1F")})
    err = {m: np.abs(p - obs)[keep] for m, p in pred.items()}
    print(f"[{split}] n {keep.sum()}  " + "  ".join(f"{m} mean {e.mean():.3f} median {np.median(e):.3f}" for m, e in err.items()))
    uniq, inv = np.unique(groups[keep], return_inverse=True)
    counts = np.bincount(inv)
    idx = rng.integers(0, len(uniq), size=(10000, len(uniq)))
    for a, b in (("F", "ratio_Nd"), ("ratio_Nd", "M1F")):
        d = err[a] - err[b]
        lo, hi = np.percentile(np.bincount(inv, weights=d)[idx].sum(1) / counts[idx].sum(1), [2.5, 97.5])
        print(f"   {a} - {b}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
