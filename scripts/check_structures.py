"""Compare heavy-atom counts of the stored molfiles with SRD 46 formula strings.

Run from research_ree:  .venv/Scripts/python -I scripts/check_structures.py
"""
import csv
import re
import sys
from collections import Counter
from pathlib import Path

from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_srd46 import read_dump  # noqa: E402

RDLogger.DisableLog("rdApp.*")
rows = list(csv.DictReader(open("data/processed/ln_logk1.csv", encoding="utf-8")))
formula = {r[0]: r[2] for r in read_dump(Path("data/extracted/liganden.txt"))}
ligs = {r["ligand_id"]: r for r in rows}
result, bad = Counter(), []
for lid, r in ligs.items():
    if not r["smiles"]:
        result["no SMILES"] += 1
        continue
    text = re.sub(r"<[^>]+>", "", formula.get(lid, ""))
    ref = {el: int(n or 1) for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", text)}
    if "C" not in ref:
        result["no usable formula"] += 1
        continue
    mol = Chem.MolFromSmiles(r["smiles"])
    got = Counter(a.GetSymbol() for a in mol.GetAtoms())
    diff = {el: (ref.get(el, 0), got.get(el, 0)) for el in "C N O P S".split() if ref.get(el, 0) != got.get(el, 0)}
    result["mismatch" if diff else "match"] += 1
    if diff:
        bad.append((lid, r["name"], text, diff))
print(dict(result))
for b in bad:
    print(b)
