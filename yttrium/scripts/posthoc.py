"""POST HOC (not in rules.md): does one donor count explain Y-Ho?  Run from research_ree."""
import csv, sys
from collections import Counter
import numpy as np
from rdkit import Chem
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold
sys.path += ["scripts", "yttrium/scripts"]
from analysis import load, select
from main_analysis import SMARTS
from pilot import featurize

ligs = select(load())
_, sim = featurize(ligs)
cl = connected_components(sim >= 0.6, directed=False)[1]
pat = Chem.MolFromSmarts(SMARTS["amine"])
nN = np.array([min(len(l["mol"].GetSubstructMatches(pat)), 3) for l in ligs])
y = np.array([l["v"]["Y"] - l["v"]["Ho"] for l in ligs])
for k in range(4):
    v = y[nN == k]
    print(f"amine N={k}{'+' if k == 3 else ''}: n {len(v):3d} median {np.median(v):+.2f} IQR {np.percentile(v, [25, 75]).round(2)}")
pred = np.zeros(len(y))
for seed in range(3):
    for tr, te in GroupKFold(10, shuffle=True, random_state=seed).split(y, groups=cl):
        for i in te:
            same = y[tr][nN[tr] == nN[i]]
            pred[i] += np.median(same if len(same) else y[tr]) / 3
print(f"cluster split, amine-count median only: MAE {np.abs(pred - y).mean():.3f}")
rows = [r for r in csv.DictReader(open("yttrium/results/predictions.csv", encoding="utf-8")) if r["split"] == "cluster" and r["target"] == "Y-Ho"]
for c, k in Counter(r["class"] for r in rows).most_common(4):
    s = [r for r in rows if r["class"] == c]
    print(f"{c[:40]:40s} n {k:3d} " + " ".join(f"{m} {np.mean([abs(float(r[m]) - float(r['observed'])) for r in s]):.3f}" for m in "GCDF"))
