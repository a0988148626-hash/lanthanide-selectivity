"""Y position among lanthanides from ligand structure (see ../rules.md).

Run from research_ree:  .venv/Scripts/python -E -P -X utf8 yttrium/scripts/analysis.py
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold

sys.path.append("scripts")
from load_srd46 import CONST_K, K1_BETA, LN, decode_mol, read_dump  # noqa: E402
from main_analysis import donor_features, lad_line  # noqa: E402
from noise import half_range  # noqa: E402
from pilot import featurize, forest  # noqa: E402

RDLogger.DisableLog("rdApp.*")
SRC = Path("data/extracted")
OUT = Path("yttrium/results")
SEEDS = range(3)
RAD = {"Y": 1.019, "Ho": 1.015, "Dy": 1.027}
TARGETS = ["Ho", "La", "Gd", "Lu"]


def load():
    metals = {r[0]: r[2] for r in read_dump(SRC / "metal.txt")}
    cells = defaultdict(lambda: defaultdict(list))
    for r in read_dump(SRC / "verkn_ligand_metal.txt"):
        lig, metal, beta, ctype, temp, ionic, const = r[1:8]
        m = metals.get(metal)
        if m not in LN + ["Y"] or m == "Pm" or beta != K1_BETA or ctype != CONST_K:
            continue
        try:
            value, T, I = float(const), float(temp), float(ionic)
        except ValueError:
            continue
        cells[(lig, T, I, r[11], r[10])][m].append((value, half_range(const, r[9])))
    groups = {}
    for key, by_metal in cells.items():
        out = {}
        for m, v in by_metal.items():
            vals = [x for x, _ in v]
            if max(vals) - min(vals) <= 0.5:
                es = [e for _, e in v if e is not None]
                out[m] = (float(np.median(vals)), max(es) if es else None)
        groups[key] = out
    return groups


def select(groups):
    best = {}
    for k, v in groups.items():
        if "Y" not in v or "Ho" not in v:
            continue
        rank = (-len(v), abs(k[1] - 25), abs(k[2] - 0.1), k[4])
        if k[0] not in best or rank < best[k[0]][0]:
            best[k[0]] = (rank, v)
    names = {r[0]: r[1] for r in read_dump(SRC / "liganden.txt")}
    classes = {r[0]: r[1] for r in read_dump(SRC / "ligand_class.txt")}
    cls = {r[0]: classes.get(r[6], "") for r in read_dump(SRC / "liganden.txt")}
    mols = {r[1]: r[2] for r in read_dump(SRC / "mol_data.txt")}
    ligs, fail = [], Counter()
    for lid in sorted(best):
        mol = None
        if lid in mols:
            try:
                mol = Chem.MolFromMolBlock(decode_mol(mols[lid]))
            except Exception:
                pass
        if mol is not None:
            mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
        if mol is None or mol.GetNumAtoms() == 0:
            fail["no usable structure"] += 1
            continue
        ligs.append({"id": lid, "name": names.get(lid, ""), "cls": cls.get(lid, ""), "mol": mol,
                     "group": Chem.MolToSmiles(mol, isomericSmiles=False), "cell": best[lid][1],
                     "v": {m: x for m, (x, _) in best[lid][1].items()}})
    print(f"ligands with Y and Ho: {len(best)} | used: {len(ligs)} | {dict(fail)}")
    return ligs


def noise(ligs, groups):
    ids = {l["id"] for l in ligs}
    print("\n== noise ==")
    for x in TARGETS:
        obs, lim = [], []
        for l in ligs:
            c = l["cell"]
            if x in c and c[x][1] is not None and c["Y"][1] is not None:
                obs.append(abs(c["Y"][0] - c[x][0]))
                lim.append(np.hypot(c["Y"][1], c[x][1]))
        by = defaultdict(list)
        for (lig, T, I, _, _), v in groups.items():
            if lig in ids and "Y" in v and x in v:
                by[lig].append((T, I, v["Y"][0] - v[x][0]))
        diffs = []
        for v in by.values():
            here = [abs(a[2] - b[2]) for i, a in enumerate(v) for b in v[i + 1:] if abs(a[0] - b[0]) <= 5 and a[1] != b[1]]
            if here:
                diffs.append(np.median(here))
        sigma = np.median(diffs) / 0.954
        y = np.array([l["v"]["Y"] - l["v"][x] for l in ligs if x in l["v"]])
        print(f"Y-{x}: n {len(y)} median {np.median(y):+.3f}  mean |y-median| {np.abs(y - np.median(y)).mean():.3f} | "
              f"listed range n {len(obs)}: med|obs| {np.median(obs):.2f} med noise {np.median(lim):.3f} "
              f"share |obs|<=noise {np.mean(np.array(obs) <= np.array(lim) + 1e-9):.2f} | "
              f"repeat n {len(diffs)} sigma {sigma:.3f} ideal MAE {0.8 * sigma:.3f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    groups = load()
    ligs = select(groups)
    noise(ligs, groups)
    X, sim = featurize(ligs)
    D = donor_features(ligs)
    n = len(ligs)
    cls = np.array([l["cls"] for l in ligs])
    structure = np.unique([l["group"] for l in ligs], return_inverse=True)[1]
    cluster = connected_components(sim >= 0.6, directed=False)[1]
    splits = {"ligand": structure, "cluster": cluster}
    print(f"\nstructure groups {len(set(structure))} | clusters {len(set(cluster))} | largest cluster {Counter(cluster).most_common(1)[0][1]}")

    def get(m):
        return np.array([l["v"].get(m, np.nan) for l in ligs])

    Y, La, Ho, Dy = get("Y"), get("La"), get("Ho"), get("Dy")
    rng = np.random.default_rng(0)
    rows = []
    for split, g in splits.items():
        for x in TARGETS:
            y = Y - get(x)
            have = ~np.isnan(y)
            pred = {m: np.zeros(n) for m in "GCDKF"}
            if x != "La":
                pred["R"] = np.zeros(n)
            base = np.zeros(n)
            for seed in SEEDS:
                for train, test in GroupKFold(10, shuffle=True, random_state=seed).split(X, groups=g):
                    assert not set(g[train]) & set(g[test])
                    tr, te = train[have[train]], test[have[test]]
                    if not len(te):
                        continue
                    med = np.median(y[tr])
                    base[te] += med
                    pred["G"][te] += med
                    pred["D"][te] += forest(seed).fit(D[tr], y[tr]).predict(D[te])
                    pred["F"][te] += forest(seed).fit(X[tr], y[tr]).predict(X[te])
                    for i in te:
                        order = np.argsort(-sim[i, tr], kind="stable")
                        pred["K"][i] += np.median(y[tr][order[:5]])
                        same = y[tr][cls[tr] == cls[i]]
                        pred["C"][i] += np.median(same) if len(same) else med
                    if x != "La":
                        z = get(x) - La
                        cal = tr[~np.isnan(z[tr])]
                        a, b = lad_line(z[cal], y[cal])
                        pred["R"][te] += np.where(np.isnan(z[te]), med, a + b * np.nan_to_num(z[te]))
                print(split, x, "seed", seed, file=sys.stderr, flush=True)
            pred = {m: p / len(SEEDS) for m, p in pred.items()}
            base /= len(SEEDS)
            if x == "Ho":
                # radius interpolation between Dy and Ho; needs both measured
                pred["I"] = (RAD["Y"] - RAD["Ho"]) / (RAD["Dy"] - RAD["Ho"]) * (Dy - Ho)
            err = {m: np.abs(p - y) for m, p in pred.items()}
            print(f"\n== {split} split, Y-{x}, n {have.sum()} ==")
            for m, e in err.items():
                ok = have & ~np.isnan(e)
                big = ok & (np.abs(y - base) >= 0.1)
                hit = np.mean(np.sign(pred[m][big] - base[big]) == np.sign(y[big] - base[big]))
                print(f"  {m}: MAE {e[ok].mean():.3f}  medAE {np.median(e[ok]):.3f}  n {ok.sum()}  direction {hit:.2f} (n={big.sum()})")

            def ci(a, b):
                uniq, inv = np.unique(g[have], return_inverse=True)
                counts = np.bincount(inv)
                idx = rng.integers(0, len(uniq), size=(10000, len(uniq)))
                d = (err[a] - err[b])[have]
                sums = np.bincount(inv, weights=d)
                lo, hi = np.percentile(sums[idx].sum(1) / counts[idx].sum(1), [2.5, 97.5])
                return f"{a}-{b} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] (relative {d.mean() / err[a][have].mean():+.0%})"

            ref = min("GCD", key=lambda m: err[m][have].mean())
            print("  ", ci(ref, "F"), "|", ci("G", "F"), "|", ci("G", "D"), "|", ci("G", "C"))
            for i in np.flatnonzero(have):
                rows.append([split, f"Y-{x}", ligs[i]["id"], cls[i], int(cluster[i]), round(float(y[i]), 3)]
                            + [round(float(pred[m][i]), 4) if m in pred and not np.isnan(pred[m][i]) else "" for m in "GCDKFRI"])
    with open(OUT / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "target", "ligand_id", "class", "cluster", "observed", "G", "C", "D", "K", "F", "R", "I"])
        w.writerows(rows)

    # descriptive: which lanthanide is Y closest to
    print("\n== nearest lanthanide to Y (ligands with >=10 Ln; ties split) ==")
    near = Counter()
    for l in ligs:
        ln = {m: v for m, v in l["v"].items() if m != "Y"}
        if len(ln) >= 10:
            d = min(abs(v - l["v"]["Y"]) for v in ln.values())
            tied = [m for m, v in ln.items() if abs(v - l["v"]["Y"]) <= d + 1e-9]
            for m in tied:
                near[m] += 1 / len(tied)
    print({m: round(near[m], 1) for m in LN if m in near})
    print("\n== Y-Ho by ligand class (n>=5) ==")
    for c, k in Counter(cls).most_common():
        if k >= 5:
            v = np.array([l["v"]["Y"] - l["v"]["Ho"] for l in ligs if l["cls"] == c])
            print(f"  {c[:50]:50s} n {k:3d} median {np.median(v):+.2f} IQR {np.percentile(v, [25, 75]).round(2)}")


if __name__ == "__main__":
    main()
