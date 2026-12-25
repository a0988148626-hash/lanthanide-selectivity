"""Estimate the experimental uncertainty of delta log K1 (see rules_noise.md).

Run from research_ree:  .venv/Scripts/python -E -P -X utf8 scripts/noise.py
"""
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
from load_srd46 import CONST_K, K1_BETA, LN, read_dump  # noqa: E402
from pilot import ADJ, PAIRS, select_ligands  # noqa: E402


def half_range(const, err):
    """'+/-5' on '9.57' -> 0.05. Returns None when SRD 46 lists no range ('0')."""
    m = re.fullmatch(r"(\+/-|\+|-)(\d+)", err.strip())
    if not m:
        return None
    decimals = len(const.split(".")[1]) if "." in const else 0
    return int(m.group(2)) * 10 ** -decimals


def raw_cells():
    metals = {r[0]: r[2] for r in read_dump(Path("data/extracted/metal.txt"))}
    cells = defaultdict(list)
    for r in read_dump(Path("data/extracted/verkn_ligand_metal.txt")):
        lig, metal, beta, ctype, temp, ionic, const = r[1:8]
        if metals.get(metal) not in LN or beta != K1_BETA or ctype != CONST_K:
            continue
        try:
            value, T, I = float(const), float(temp), float(ionic)
        except ValueError:
            continue
        cells[(lig, T, I, r[11], r[10])].append((metals[metal], value, half_range(const, r[9])))
    groups = {}
    for key, rows in cells.items():
        by_metal = defaultdict(list)
        for metal, value, e in rows:
            by_metal[metal].append((value, e))
        out = {}
        for metal, v in by_metal.items():
            vals = [x for x, _ in v]
            if max(vals) - min(vals) <= 0.5:
                es = [e for _, e in v if e is not None]
                out[metal] = (float(np.median(vals)), max(es) if es else None)
        groups[key] = out
    return groups


def main():
    ligs = select_ligands()
    groups = raw_cells()
    chosen = {}
    for lig in ligs:
        cands = [k for k, v in groups.items() if k[0] == lig["id"] and k[1] == lig["T"] and k[2] == lig["I"]
                 and {m: x for m, (x, _) in v.items() if m != "Pm"} == lig["v"]]
        assert cands, lig["id"]
        chosen[lig["id"]] = groups[cands[0]]

    # how often is a range listed at all
    cells = [e for g in chosen.values() for m, (_, e) in g.items() if m != "Pm"]
    known = [e for e in cells if e is not None]
    print(f"values used: {len(cells)} | with a listed range: {len(known)} ({len(known) / len(cells):.0%})")
    print("half-range quartiles:", np.round(np.percentile(known, [25, 50, 75, 90]), 3), "| exactly 0:", sum(e == 0 for e in known))

    print("\n== method 1: both values have a listed range ==")
    print("pair    n_all | n_range  med|obs|  med noise  share |obs|<=noise")
    for a, b in PAIRS:
        n_all, obs, noise = 0, [], []
        for g in chosen.values():
            if a in g and b in g:
                n_all += 1
                if g[a][1] is not None and g[b][1] is not None:
                    obs.append(abs(g[b][0] - g[a][0]))
                    noise.append(float(np.hypot(g[a][1], g[b][1])))
        obs, noise = np.array(obs), np.array(noise)
        share = np.mean(obs <= noise + 1e-9) if len(obs) else float("nan")
        print(f"{a}-{b}  {n_all:4d} | {len(obs):4d}   {np.median(obs):.2f}     {np.median(noise):.3f}     {share:.2f}")

    print("\n== method 2: same ligand, two condition groups (|dT|<=5, different I) ==")
    by_lig = defaultdict(list)
    ids = {l["id"] for l in ligs}
    for (lig, T, I, solv, foot), v in groups.items():
        if lig in ids:
            by_lig[lig].append((T, I, v))
    print("pair   ligands  med|diff|  p90|diff|  sign flip (|obs|>=0.1)")
    pooled = defaultdict(list)
    for a, b in PAIRS:
        diffs, flips = [], []
        for lig, conds in by_lig.items():
            ds = [(T, I, v[b][0] - v[a][0]) for T, I, v in conds if a in v and b in v]
            here, fl = [], []
            for i, (T1, I1, d1) in enumerate(ds):
                for T2, I2, d2 in ds[i + 1:]:
                    if abs(T1 - T2) <= 5 and I1 != I2:
                        here.append(abs(d1 - d2))
                        if abs(d1) >= 0.1:
                            fl.append(np.sign(d1) != np.sign(d2))
            if here:  # one number per ligand so that well-studied ligands do not dominate
                diffs.append(np.median(here))
                if fl:
                    flips.append(np.mean(fl))
        kind = "adjacent" if (a, b) in ADJ else f"{a}-{b}"
        pooled[kind] += diffs
        if diffs:
            print(f"{a}-{b}  {len(diffs):4d}      {np.median(diffs):.3f}     {np.percentile(diffs, 90):.3f}     "
                  f"{np.mean(flips) if flips else float('nan'):.2f} (n={len(flips)})")
    for kind in ("adjacent", "La-Lu"):
        d = np.array(pooled[kind])
        sigma = np.median(d) / 0.954
        print(f"pooled {kind}: n {len(d)}, median |diff| {np.median(d):.3f} -> sigma(delta) ~ {sigma:.3f}, ideal-model MAE ~ {0.8 * sigma:.3f}")


if __name__ == "__main__":
    main()
