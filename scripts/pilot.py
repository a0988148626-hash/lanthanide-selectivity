"""Topic 1 pilot: predict pairwise delta log K1 for unseen ligands. Follows rules_pilot.md.

Run from research_ree:  .venv/Scripts/python -E -P -X utf8 scripts/pilot.py
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold

RDLogger.DisableLog("rdApp.*")
ORDER = "La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm Yb Lu".split()
RADIUS = dict(zip(ORDER, [1.160, 1.143, 1.126, 1.109, 1.079, 1.066, 1.053, 1.040, 1.027, 1.015, 1.004, 0.994, 0.985, 0.977]))
ADJ = list(zip(ORDER[:-1], ORDER[1:]))
FAR = [("La", "Nd"), ("La", "Gd"), ("La", "Lu"), ("Nd", "Dy"), ("Gd", "Lu")]
PAIRS = ADJ + FAR
SEEDS = range(10)
OUT = Path("results")


def select_ligands():
    cells = defaultdict(list)
    info = {}
    for r in csv.DictReader(open("data/processed/ln_logk1.csv", encoding="utf-8")):
        if r["metal"] not in ORDER or not r["smiles"]:
            continue
        key = (r["ligand_id"], float(r["T"]), float(r["I"]), r["solvent"], r["footnote"])
        cells[key + (r["metal"],)].append(float(r["logK1"]))
        info[r["ligand_id"]] = r
    groups = defaultdict(dict)
    dropped = 0
    for k, v in cells.items():
        if max(v) - min(v) > 0.5:
            dropped += 1
            continue
        groups[k[:-1]][k[-1]] = float(np.median(v))
    best = {}
    for k, v in groups.items():
        if len(v) < 5:
            continue
        rank = (-len(v), abs(k[1] - 25), abs(k[2] - 0.1), k[4])
        if k[0] not in best or rank < best[k[0]][0]:
            best[k[0]] = (rank, k[1], k[2], v)
    ligs = []
    for lid in sorted(best):
        mol = Chem.MolFromSmiles(info[lid]["smiles"])
        if mol is None:
            continue
        _, T, ionic, values = best[lid]
        ligs.append({"id": lid, "name": info[lid]["name"], "cls": info[lid]["ligand_class"], "mol": mol,
                     "group": Chem.MolToSmiles(mol, isomericSmiles=False), "T": T, "I": ionic, "v": values})
    print(f"ligands: {len(ligs)} | structure groups: {len({l['group'] for l in ligs})} | conflicting cells dropped: {dropped}")
    return ligs


def featurize(ligs):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fps = [gen.GetFingerprint(l["mol"]) for l in ligs]
    X = []
    for l, fp in zip(ligs, fps):
        m = l["mol"]
        atoms = Counter(a.GetSymbol() for a in m.GetAtoms())
        arr = np.zeros(1024)
        DataStructs.ConvertToNumpyArray(fp, arr)
        desc = [atoms["N"], atoms["O"], atoms["P"], atoms["S"], Chem.GetFormalCharge(m), Descriptors.MolWt(m),
                Descriptors.NumRotatableBonds(m), Descriptors.RingCount(m)]
        X.append(np.concatenate([arr, desc]))
    sim = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])
    return np.array(X), sim


def forest(seed):
    return RandomForestRegressor(n_estimators=500, max_features=0.33, random_state=seed, n_jobs=-1)


def main():
    OUT.mkdir(exist_ok=True)
    ligs = select_ligands()
    X, sim = featurize(ligs)
    groups = np.array([l["group"] for l in ligs])
    n = len(ligs)
    delta = np.array([[l["v"][b] - l["v"][a] if a in l["v"] and b in l["v"] else np.nan for a, b in PAIRS] for l in ligs])
    methods = ["B_median", "B_mean", "RF", "NN1", "NN5"]
    total = {m: np.zeros_like(delta) for m in methods}

    for seed in SEEDS:
        for train, test in GroupKFold(10, shuffle=True, random_state=seed).split(X, groups=groups):
            assert not set(groups[train]) & set(groups[test])
            for j in range(len(PAIRS)):
                tr = train[~np.isnan(delta[train, j])]
                te = test[~np.isnan(delta[test, j])]
                if not len(te):
                    continue
                y = delta[tr, j]
                total["B_median"][te, j] += np.median(y)
                total["B_mean"][te, j] += y.mean()
                total["RF"][te, j] += forest(seed).fit(X[tr], y).predict(X[te])
                for i in te:
                    near = np.argsort(-sim[i, tr], kind="stable")
                    total["NN1"][i, j] += y[near[0]]
                    total["NN5"][i, j] += np.median(y[near[:5]])
        print("seed", seed, "done", flush=True)
    pred = {m: np.where(np.isnan(delta), np.nan, t / len(SEEDS)) for m, t in total.items()}
    err = {m: np.abs(p - delta) for m, p in pred.items()}

    with open(OUT / "pilot_predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["ligand_id", "name", "class", "pair", "observed"] + methods)
        for i, l in enumerate(ligs):
            for j, (a, b) in enumerate(PAIRS):
                if not np.isnan(delta[i, j]):
                    w.writerow([l["id"], l["name"], l["cls"], f"{a}-{b}", round(delta[i, j], 3)]
                               + [round(pred[m][i, j], 4) for m in methods])

    # primary endpoints
    rng = np.random.default_rng(0)
    print("\n== primary endpoints (MAE, log units; improvement = B_median - method) ==")
    per_ligand = {}
    for label, cols in [("A adjacent", list(range(len(ADJ)))), ("B La-Lu", [PAIRS.index(("La", "Lu"))])]:
        have = ~np.all(np.isnan(delta[:, cols]), axis=1)
        score = {m: np.nanmean(err[m][have][:, cols], axis=1) for m in methods}
        per_ligand[label] = (have, score)
        g = groups[have]
        uniq, inv = np.unique(g, return_inverse=True)
        counts = np.bincount(inv)
        idx = rng.integers(0, len(uniq), size=(10000, len(uniq)))
        print(f"\n[{label}] ligands {have.sum()}, groups {len(uniq)}")
        for m in methods:
            line = f"  {m:9s} MAE {score[m].mean():.3f}"
            if m != "B_median":
                sums = np.bincount(inv, weights=score["B_median"] - score[m])
                boot = sums[idx].sum(1) / counts[idx].sum(1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                line += f" | improvement {(score['B_median'] - score[m]).mean():+.3f}  95% [{lo:+.3f}, {hi:+.3f}]"
            print(line)

    print("\n== per pair: n, median |obs|, MAE, sign accuracy where |obs|>=0.1 ==")
    for j, (a, b) in enumerate(PAIRS):
        ok = ~np.isnan(delta[:, j])
        d = delta[ok, j]
        big = np.abs(d) >= 0.1
        sign = {m: np.mean(np.sign(pred[m][ok, j][big]) == np.sign(d[big])) for m in ("B_median", "RF")}
        print(f"  {a}-{b}: n {ok.sum():3d} med {np.median(np.abs(d)):.2f} | MAE B {err['B_median'][ok, j].mean():.3f} "
              f"RF {err['RF'][ok, j].mean():.3f} NN1 {err['NN1'][ok, j].mean():.3f} | sign(n={big.sum()}) B {sign['B_median']:.2f} RF {sign['RF']:.2f}")

    print("\n== by ligand class (descriptive) ==")
    cls = np.array([l["cls"] for l in ligs])
    for label, (have, score) in per_ligand.items():
        print(f"[{label}]")
        for c, k in Counter(cls[have]).most_common(7):
            sel = cls[have] == c
            print(f"  {c[:45]:45s} n {k:3d} B {score['B_median'][sel].mean():.3f} RF {score['RF'][sel].mean():.3f}")

    # secondary: log K1 itself, row split vs ligand split
    rows = [(i, m) for i, l in enumerate(ligs) for m in ORDER if m in l["v"]]
    R = np.array([np.concatenate([X[i], [ORDER.index(m), RADIUS[m], ligs[i]["T"], ligs[i]["I"]]]) for i, m in rows])
    y = np.array([ligs[i]["v"][m] for i, m in rows])
    g = np.array([groups[i] for i, _ in rows])
    print(f"\n== direct log K1 model, rows {len(y)} ==")
    for label, splits in [("random rows", KFold(10, shuffle=True, random_state=0).split(R)),
                          ("unseen ligand", GroupKFold(10, shuffle=True, random_state=0).split(R, groups=g))]:
        p = np.zeros_like(y)
        for train, test in splits:
            p[test] = forest(0).fit(R[train], y[train]).predict(R[test])
        r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
        table = {(i, m): v for (i, m), v in zip(rows, p)}
        adj = [np.mean(e) for i, l in enumerate(ligs)
               if (e := [abs(table[i, b] - table[i, a] - (l["v"][b] - l["v"][a])) for a, b in ADJ if a in l["v"] and b in l["v"]])]
        lalu = [abs(table[i, "Lu"] - table[i, "La"] - (l["v"]["Lu"] - l["v"]["La"]))
                for i, l in enumerate(ligs) if "La" in l["v"] and "Lu" in l["v"]]
        print(f"  {label:14s} R2 {r2:.3f}  MAE {np.abs(y - p).mean():.2f} | derived delta MAE: adjacent {np.mean(adj):.3f}, La-Lu {np.mean(lalu):.3f}")

    print("\nspot check:")
    for l in ligs:
        if any(t in l["name"] for t in ("(EDTA)", "(NTA)", "(DTPA)")):
            print(" ", l["name"][:70], l["group"], {k: l["v"][k] for k in ("La", "Gd", "Lu") if k in l["v"]})


if __name__ == "__main__":
    main()
