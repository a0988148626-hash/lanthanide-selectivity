"""POST HOC robustness checks for the topic 1 pilot (chosen after seeing the primary results).

Run from research_ree:  .venv/Scripts/python -E -P -X utf8 scripts/posthoc.py
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.append(str(Path(__file__).resolve().parent))
from pilot import ADJ, PAIRS, featurize, forest, select_ligands  # noqa: E402

FORMULA_MISMATCH = set("6095 6096 6119 6266 6360 6361 6766 7677 7678 8669 9300 9303 9304 9305 9306 9307 9308 9309 9330 9331 9332 9488".split())
ENDPOINTS = [("A adjacent", list(range(len(ADJ)))), ("B La-Lu", [PAIRS.index(("La", "Lu"))])]


def report(title, delta, preds, groups, keep):
    print(f"\n== {title} ==")
    rng = np.random.default_rng(0)
    for label, cols in ENDPOINTS:
        have = keep & ~np.all(np.isnan(delta[:, cols]), axis=1)
        score = {m: np.nanmean(np.abs(p - delta)[have][:, cols], axis=1) for m, p in preds.items()}
        uniq, inv = np.unique(groups[have], return_inverse=True)
        counts = np.bincount(inv)
        idx = rng.integers(0, len(uniq), size=(10000, len(uniq)))
        parts = [f"[{label}] n {have.sum()}"] + [f"{m} {s.mean():.3f}" for m, s in score.items()]
        ref = list(score)[0]
        sums = np.bincount(inv, weights=score[ref] - score["RF"])
        lo, hi = np.percentile(sums[idx].sum(1) / counts[idx].sum(1), [2.5, 97.5])
        parts.append(f"| {ref}-RF {(score[ref] - score['RF']).mean():+.3f} 95% [{lo:+.3f}, {hi:+.3f}]")
        print("  " + "  ".join(parts))


def cross_validate(X, delta, split_groups, cls, seeds):
    total = {m: np.zeros_like(delta) for m in ("class_median", "RF", "global_median")}
    for seed in seeds:
        for train, test in GroupKFold(10, shuffle=True, random_state=seed).split(X, groups=split_groups):
            for j in range(len(PAIRS)):
                tr = train[~np.isnan(delta[train, j])]
                te = test[~np.isnan(delta[test, j])]
                if not len(te):
                    continue
                y = delta[tr, j]
                total["global_median"][te, j] += np.median(y)
                total["RF"][te, j] += forest(seed).fit(X[tr], y).predict(X[te])
                for i in te:
                    same = y[cls[tr] == cls[i]]
                    total["class_median"][i, j] += np.median(same) if len(same) else np.median(y)
    return {m: np.where(np.isnan(delta), np.nan, t / len(seeds)) for m, t in total.items()}


def main():
    ligs = select_ligands()
    X, sim = featurize(ligs)
    groups = np.array([l["group"] for l in ligs])
    cls = np.array([l["cls"] for l in ligs])
    ids = np.array([l["id"] for l in ligs])
    delta = np.array([[l["v"][b] - l["v"][a] if a in l["v"] and b in l["v"] else np.nan for a, b in PAIRS] for l in ligs])
    everyone = np.ones(len(ligs), bool)

    same_split = cross_validate(X, delta, groups, cls, range(3))
    report("1. stronger baseline: median of the same ligand class (ligand split, 3 seeds)", delta, same_split, groups, everyone)
    report("2. without the formula-mismatch ligands (predictions from 1)", delta, same_split, groups, ~np.isin(ids, list(FORMULA_MISMATCH)))
    report("3. without EDTA derivatives (predictions from 1)", delta, same_split, groups, cls != "EDTA and derivatives")

    # nearest other structure group
    other = np.where(groups[:, None] != groups[None, :], sim, -1).max(1)
    for lo, hi in [(0, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]:
        report(f"4. nearest other ligand Tanimoto in [{lo}, {hi}) (predictions from 1)", delta, same_split, groups, (other >= lo) & (other < hi))

    held = cross_validate(X, delta, cls, cls, range(3))
    held = {"global_median": held["global_median"], "RF": held["RF"]}
    report("5. whole ligand class held out (10 folds over classes, 3 seeds)", delta, held, cls, everyone)


if __name__ == "__main__":
    main()
