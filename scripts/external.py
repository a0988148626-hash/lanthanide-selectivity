"""External test on post-SRD46 ligands (rules_external.md).

Run from research_ree:  .venv/Scripts/python -E -P -X utf8 scripts/external.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors
from sklearn.model_selection import GroupKFold

sys.path.append(str(Path(__file__).resolve().parent))
from main_analysis import donor_features, lad_line  # noqa: E402
from pilot import featurize, forest, select_ligands  # noqa: E402

train = select_ligands()
rows = list(csv.DictReader(open("data/external/ligands.csv", encoding="utf-8")))
test = [{"mol": Chem.MolFromSmiles(r["smiles"])} for r in rows]
known = {l["group"] for l in train}
for r, t in zip(rows, test):
    assert Chem.MolToSmiles(t["mol"], isomericSmiles=False) not in known, r["name"]
    print(r["name"], rdMolDescriptors.CalcMolFormula(t["mol"]))

X, sim = featurize(train + test)
D = donor_features(train + test)
n = len(train)
get = lambda m: np.array([l["v"].get(m, np.nan) for l in train])
La, Nd, Lu = get("La"), get("Nd"), get("Lu")
y, lanu = Lu - La, Nd - La
tr = np.flatnonzero(~np.isnan(y))
cal = tr[~np.isnan(lanu[tr])]
groups = np.array([l["group"] for l in train])

obs = np.array([float(r["Lu"]) - float(r["La"]) for r in rows])
tLa = np.array([float(r["La"]) for r in rows])
tNd = np.array([float(r["Nd"]) if r["Nd"] else np.nan for r in rows])
tlanu = tNd - tLa
te = np.arange(n, n + len(rows))
pred = {}
pred["G"] = np.full(len(rows), np.median(y[tr]))
pred["D"] = np.mean([forest(s).fit(D[tr], y[tr]).predict(D[te]) for s in range(3)], 0)
pred["K"] = np.array([np.median(y[tr][np.argsort(-sim[i, tr], kind="stable")[:5]]) for i in te])
pred["F"] = np.mean([forest(s).fit(X[tr], y[tr]).predict(X[te]) for s in range(3)], 0)
a, b = lad_line(lanu[cal], y[cal])
pred["M1"] = a + b * tlanu
Z = np.column_stack([X[:n], np.nan_to_num(lanu)])
Zt = np.column_stack([X[te], np.nan_to_num(tlanu)])
pred["M1F"] = np.where(np.isnan(tlanu), np.nan, np.mean([forest(s).fit(Z[cal], y[cal]).predict(Zt) for s in range(3)], 0))
for name, x, tx in (("ratio_La", La, tLa), ("ratio_Nd", Nd, tNd)):
    idx = tr[~np.isnan(x[tr])]
    ratio, weight = Lu[idx] / x[idx], np.abs(x[idx])
    order = np.argsort(ratio)
    beta = ratio[order][np.searchsorted(np.cumsum(weight[order]), weight.sum() / 2)]
    pred[name] = beta * tx - tLa
qs = []
for s in range(3):
    resid = []
    for itr, ite in GroupKFold(10, shuffle=True, random_state=s).split(tr, groups=groups[tr]):
        resid.extend(np.abs(y[tr[ite]] - forest(s).fit(X[tr[itr]], y[tr[itr]]).predict(X[tr[ite]])))
    resid = np.sort(resid)
    qs.append(resid[int(np.ceil(0.9 * (len(resid) + 1))) - 1])
q = float(np.mean(qs))

near = sim[np.ix_(te, tr)].max(1)
names = list(pred)
print(f"\ntraining ligands with La-Lu: {len(tr)} | F 90% interval half-width {q:.2f}")
print(f"{'ligand':11s} sim   obs    " + "  ".join(f"{m:>8s}" for m in names))
for i, r in enumerate(rows):
    print(f"{r['name']:11s} {near[i]:.2f} {obs[i]:+.2f}  " + "  ".join(f"{pred[m][i]:+8.2f}" for m in names))
have = ~np.isnan(tlanu)
for label, mask in (("all", np.ones(len(rows), bool)), ("with La-Nd", have)):
    print(f"MAE {label} (n={mask.sum()}): " + "  ".join(f"{m} {np.nanmean(np.abs(pred[m] - obs)[mask]):.2f}" for m in names
                                                        if not np.isnan(pred[m][mask]).any()))
print(f"interval covers {int((np.abs(pred['F'] - obs) <= q).sum())}/{len(rows)}")
with open("results/external_predictions.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["name", "nearest_train_tanimoto", "observed"] + names + ["F_halfwidth"])
    for i, r in enumerate(rows):
        w.writerow([r["name"], round(float(near[i]), 3), round(float(obs[i]), 2)] + [round(float(pred[m][i]), 3) for m in names] + [round(q, 3)])
