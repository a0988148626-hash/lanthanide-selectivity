"""Inventory and noise of Y vs Ln data (no models). Run from research_ree."""
import sys, re
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
sys.path.append("scripts")
from load_srd46 import read_dump, LN, K1_BETA, CONST_K
E = Path("data/extracted")
metals = {r[0]: r[2] for r in read_dump(E/"metal.txt")}
print([ (k,v) for k,v in metals.items() if v in ("Y",)])
cells = defaultdict(lambda: defaultdict(list))
for r in read_dump(E/"verkn_ligand_metal.txt"):
    lig, metal, beta, ctype, T, I, const = r[1:8]
    m = metals.get(metal)
    if m not in LN+["Y"] or beta != K1_BETA or ctype != CONST_K: continue
    try: v, T, I = float(const), float(T), float(I)
    except ValueError: continue
    cells[(lig, T, I, r[11], r[10])][m].append((v, r[9]))
g = {k: {m: float(np.median([x for x,_ in v])) for m,v in d.items() if max(x for x,_ in v)-min(x for x,_ in v)<=0.5} for k,d in cells.items()}
yl = {k[0] for k,d in g.items() if "Y" in d}
print("Y ligands", len(yl))
for ref in ["La","Nd","Sm","Gd","Dy","Ho","Er","Lu"]:
    print(ref, "same-condition ligands", len({k[0] for k,d in g.items() if "Y" in d and ref in d}))
print("Y + >=5 Ln", len({k[0] for k,d in g.items() if "Y" in d and len(d)>=6}))
print("Y + La,Gd,Lu", len({k[0] for k,d in g.items() if all(x in d for x in ("Y","La","Gd","Lu"))}))
# condition-to-condition reproducibility of differences
for ref in ["La","Gd","Ho","Er","Lu"]:
    by = defaultdict(list)
    for (lig,T,I,s,f),d in g.items():
        if "Y" in d and ref in d: by[lig].append((T,I,d["Y"]-d[ref], d["Y"]))
    obs = [np.median([x[2] for x in v]) for v in by.values()]
    diffs, absd = [], []
    for v in by.values():
        here=[abs(a[2]-b[2]) for i,a in enumerate(v) for b in v[i+1:] if abs(a[0]-b[0])<=5 and a[1]!=b[1]]
        if here:
            diffs.append(np.median(here))
    a=np.abs(obs)
    print(f"Y-{ref}: n {len(obs)} median {np.median(obs):+.2f} |med| {np.median(a):.2f} sd {np.std(obs):.2f} IQR {np.percentile(obs,[25,75]).round(2)} | repeat n {len(diffs)} med|diff| {np.median(diffs) if diffs else np.nan:.3f} p90 {np.percentile(diffs,90) if diffs else np.nan:.3f}")
