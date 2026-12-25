"""Topic 1 main analysis, long-range selectivity and applicability domain (rules_main.md).

Run from research_ree:  .venv/Scripts/python -E -P -X utf8 scripts/main_analysis.py
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold

sys.path.append(str(Path(__file__).resolve().parent))
from pilot import FAR, featurize, forest, select_ligands  # noqa: E402

SEEDS = range(3)
SMARTS = {
    "amine": "[NX3;!$(NC=O);!$(N=*);!a;!$([N+](=O)[O-])]",
    "aromatic_n": "[n]",
    "carboxyl": "[CX3](=O)[OX2H1,OX1-]",
    "hydroxyl": "[OX2H1,OX1-;!$(OC=O);!$(OP);!$(OS);!$(O[N+])]",
    "phosphonate": "[PX4](=O)([OX2H1,OX1-])[OX2H1,OX1-]",
    "ether": "[OD2;!$(OC=O);!$(OP);!$(OS)]([#6])[#6]",
    "amide": "[NX3]C=O",
}
BINS = [(0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]


def donor_features(ligs):
    patterns = {k: Chem.MolFromSmarts(v) for k, v in SMARTS.items()}
    return np.array([[len(l["mol"].GetSubstructMatches(p)) for p in patterns.values()]
                     + [Chem.GetFormalCharge(l["mol"]), Descriptors.MolWt(l["mol"])] for l in ligs], float)


def lad_line(x, y):
    """Least absolute deviation line y = a + b x."""
    start = np.polyfit(x, y, 1)[::-1]
    res = minimize(lambda p: np.abs(y - p[0] - p[1] * x).sum(), start, method="Nelder-Mead",
                   options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 4000})
    return res.x


def main():
    ligs = select_ligands()
    X, sim = featurize(ligs)
    D = donor_features(ligs)
    n = len(ligs)
    cls = np.array([l["cls"] for l in ligs])
    structure = np.array([l["group"] for l in ligs])
    cluster = connected_components(sim >= 0.6, directed=False)[1]
    splits = {"ligand": structure, "cluster": cluster, "class": cls}
    delta = {p: np.array([l["v"][p[1]] - l["v"][p[0]] if p[0] in l["v"] and p[1] in l["v"] else np.nan for l in ligs]) for p in FAR}
    lalu, lanu = delta[("La", "Lu")], delta[("La", "Nd")]

    rows_out, results = [], {}
    for split, groups in splits.items():
        for pair in FAR:
            y = delta[pair]
            primary = pair == ("La", "Lu")
            methods = ["G", "C", "D", "K", "F"] + (["M1", "M1F"] if primary else [])
            if split == "class":
                methods.remove("C")
            pred = {m: np.zeros(n) for m in methods}
            cover, width, near = np.zeros(n), np.zeros(n), np.zeros((len(SEEDS), n))
            for s, seed in enumerate(SEEDS):
                for train, test in GroupKFold(10, shuffle=True, random_state=seed).split(X, groups=groups):
                    assert not set(groups[train]) & set(groups[test])
                    tr = train[~np.isnan(y[train])]
                    te = test[~np.isnan(y[test])]
                    if not len(te):
                        continue
                    pred["G"][te] += np.median(y[tr])
                    pred["D"][te] += forest(seed).fit(D[tr], y[tr]).predict(D[te])
                    model = forest(seed).fit(X[tr], y[tr])
                    pf = model.predict(X[te])
                    pred["F"][te] += pf
                    for i in te:
                        order = np.argsort(-sim[i, tr], kind="stable")
                        pred["K"][i] += np.median(y[tr][order[:5]])
                        near[s, i] = sim[i, tr].max()
                        if "C" in methods:
                            same = y[tr][cls[tr] == cls[i]]
                            pred["C"][i] += np.median(same) if len(same) else np.median(y[tr])
                    if primary:
                        # one measured light pair; ligands without La-Nd fall back to F
                        cal = tr[~np.isnan(lanu[tr])]
                        a, b = lad_line(lanu[cal], y[cal])
                        have = ~np.isnan(lanu[te])
                        pred["M1"][te] += np.where(have, a + b * np.nan_to_num(lanu[te]), pf)
                        Z = np.column_stack([X, np.nan_to_num(lanu)])
                        pm = forest(seed).fit(Z[cal], y[cal]).predict(Z[te])
                        pred["M1F"][te] += np.where(have, pm, pf)
                        # conformal interval for F from grouped inner folds
                        resid = []
                        for itr, ite in GroupKFold(10, shuffle=True, random_state=seed).split(tr, groups=groups[tr]):
                            inner = forest(seed).fit(X[tr[itr]], y[tr[itr]])
                            resid.extend(np.abs(y[tr[ite]] - inner.predict(X[tr[ite]])))
                        resid = np.sort(resid)
                        q = resid[min(len(resid) - 1, int(np.ceil(0.9 * (len(resid) + 1))) - 1)]
                        cover[te] += np.abs(y[te] - pf) <= q
                        width[te] += 2 * q
                print(split, pair, "seed", seed, flush=True)
            have = ~np.isnan(y)
            err = {m: np.where(have, np.abs(pred[m] / len(SEEDS) - y), np.nan) for m in methods}
            results[split, pair] = (err, have, cover / len(SEEDS), width / len(SEEDS), near)
            for i in np.flatnonzero(have):
                rows_out.append([split, f"{pair[0]}-{pair[1]}", ligs[i]["id"], ligs[i]["cls"], round(y[i], 3),
                                 round(float(near[:, i].mean()), 3)]
                                + [round(pred[m][i] / len(SEEDS), 4) if m in methods else "" for m in ["G", "C", "D", "K", "F", "M1", "M1F"]])

    with open("results/main_predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "pair", "ligand_id", "class", "observed", "nearest_train_tanimoto", "G", "C", "D", "K", "F", "M1", "M1F"])
        w.writerows(rows_out)

    rng = np.random.default_rng(0)

    def diff_ci(ea, eb, groups, have):
        uniq, inv = np.unique(groups[have], return_inverse=True)
        counts = np.bincount(inv)
        idx = rng.integers(0, len(uniq), size=(10000, len(uniq)))
        sums = np.bincount(inv, weights=(ea - eb)[have])
        lo, hi = np.percentile(sums[idx].sum(1) / counts[idx].sum(1), [2.5, 97.5])
        return f"{(ea - eb)[have].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"

    for split, groups in splits.items():
        print(f"\n===== split: {split} =====")
        for pair in FAR:
            err, have, *_ = results[split, pair]
            print(f"  {pair[0]}-{pair[1]} n {have.sum():3d}  " + "  ".join(f"{m} {np.mean(e[have]):.3f}" for m, e in err.items()))

    print("\n===== hypotheses (positive difference = second method better) =====")
    pair = ("La", "Lu")
    err, have, *_ = results["cluster", pair]
    ref = min(("C", "D"), key=lambda m: err[m][have].mean())
    print(f"H1 cluster split, {ref} - F: {diff_ci(err[ref], err['F'], cluster, have)}")
    err, have, *_ = results["ligand", pair]
    ref = min(("G", "C", "D", "K", "F"), key=lambda m: err[m][have].mean())
    print(f"H2 ligand split, {ref} - M1: {diff_ci(err[ref], err['M1'], structure, have)}")
    print(f"   ligand split, {ref} - M1F: {diff_ci(err[ref], err['M1F'], structure, have)}")
    had = have & ~np.isnan(lanu)
    print(f"   among {had.sum()} ligands that have La-Nd: {ref} {err[ref][had].mean():.3f}  M1 {err['M1'][had].mean():.3f}  M1F {err['M1F'][had].mean():.3f}")
    for split in splits:
        _, have, cover, width, _ = results[split, pair]
        print(f"H3 {split:8s} 90% interval: coverage {cover[have].mean():.3f}, mean width {width[have].mean():.2f}")

    print("\n===== applicability (La-Lu), by nearest training neighbour; pooled over ligand and cluster splits =====")
    bucket = defaultdict(list)
    for split in ("ligand", "cluster"):
        err, have, cover, width, near = results[split, pair]
        for i in np.flatnonzero(have):
            sim_i = float(near[:, i].mean())
            for lo, hi in BINS:
                if lo <= sim_i < hi:
                    bucket[split, lo].append([err[m][i] for m in ("G", "C", "D", "K", "F", "M1")] + [cover[i], width[i]])
    for (split, lo), v in sorted(bucket.items()):
        a = np.array(v).mean(0)
        print(f"  {split:7s} sim>={lo:.1f}: n {len(v):3d}  " + "  ".join(f"{m} {x:.2f}" for m, x in zip(("G", "C", "D", "K", "F", "M1"), a))
              + f"  cover {a[6]:.2f} width {a[7]:.2f}")


if __name__ == "__main__":
    main()
