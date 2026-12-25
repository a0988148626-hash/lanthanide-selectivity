"""Parse the NIST SRD 46 SQL text dumps and build the lanthanide log K1 table.

Run with:  python -I load_srd46.py <extracted_dir> <output_dir>
"""
import base64
import csv
import re
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

LN = ["La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]
K1_BETA = "812"      # beta_definition "[ML]/[M][L]"
CONST_K = "3"        # constanttyp "K" (equilibrium constant, as log10)


def read_dump(path):
    """MySQL tab dump: fields split on TAB, records on unescaped newline, \\N = NULL."""
    text = path.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n")
    rows, row, field = [], [], []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n:
            nxt = text[i + 1]
            field.append("\\N" if nxt == "N" else {"t": "\t", "n": "\n", "r": "\r"}.get(nxt, nxt))
            i += 2
            continue
        if c == "\t":
            row.append("".join(field)); field = []
        elif c == "\n":
            row.append("".join(field)); rows.append(row); row, field = [], []
        else:
            field.append(c)
        i += 1
    if field or row:
        row.append("".join(field)); rows.append(row)
    return rows


def decode_mol(encoded):
    raw = base64.b64decode(unquote(encoded))
    return zlib.decompressobj().decompress(raw, 1_000_000).decode("latin-1")


def number(s):
    try:
        return float(s)
    except ValueError:
        return None


def main(src, out):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)

    metals = {r[0]: r[2] for r in read_dump(src / "metal.txt")}
    ln_ids = {mid: sym for mid, sym in metals.items() if sym in LN}  # trivalent only (Ce4, Eu2 excluded)
    names = {r[0]: r[1] for r in read_dump(src / "liganden.txt")}
    classes = {r[0]: r[1] for r in read_dump(src / "ligand_class.txt")}
    lig_class = {r[0]: classes.get(r[6], "") for r in read_dump(src / "liganden.txt")}
    mols = {r[1]: r[2] for r in read_dump(src / "mol_data.txt")}

    vlm = read_dump(src / "verkn_ligand_metal.txt")
    print("measurement rows:", len(vlm), "| field counts:", Counter(len(r) for r in vlm).most_common(3))

    records, dropped = [], Counter()
    for r in vlm:
        lig, metal, beta, ctype, temp, ionic, const = r[1:8]
        if metal not in ln_ids or beta != K1_BETA or ctype != CONST_K:
            continue
        value = number(const)
        if value is None:
            dropped["non-numeric constant: " + const[:1]] += 1
            continue
        if number(temp) is None or number(ionic) is None:
            dropped["missing T or I"] += 1
            continue
        records.append({"ligand_id": lig, "metal": ln_ids[metal], "T": number(temp), "I": number(ionic),
                        "footnote": r[10], "solvent": r[11], "logK1": value, "error": r[9]})
    print("Ln(III) log K1 rows kept:", len(records), "| dropped:", dict(dropped))

    # structures: decode the stored molfile; canonical SMILES only if RDKit is installed
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
    except ImportError:
        Chem = None
    smiles, fail, has_mol, blocks = {}, Counter(), set(), {}
    for lig in sorted({r["ligand_id"] for r in records}):
        if lig not in mols:
            fail["no mol record"] += 1
            continue
        try:
            block = decode_mol(mols[lig])
            atoms = int(block.split("\n")[3][:3])
            assert atoms > 0 and "M  END" in block
        except Exception as exc:
            fail["bad molfile: " + type(exc).__name__] += 1
            continue
        has_mol.add(lig)
        blocks[lig] = block
        if Chem:
            m = Chem.MolFromMolBlock(block)
            if m is None:
                fail["RDKit cannot parse"] += 1
            else:
                smiles[lig] = Chem.MolToSmiles(m)
    n_lig = len({r["ligand_id"] for r in records})
    print(f"ligands with Ln log K1: {n_lig} | molfile ok: {len(has_mol)} | SMILES: {len(smiles) if Chem else 'RDKit not installed'} | failures: {dict(fail)}")
    with open(out / "ligand_molfiles.sdf", "w", encoding="utf-8", newline="\n") as fh:
        for lig, block in blocks.items():
            fh.write(block.rstrip("\n") + f"\n>  <ligand_id>\n{lig}\n\n$$$$\n")

    with open(out / "ln_logk1.csv", "w", newline="", encoding="utf-8") as fh:
        cols = ["ligand_id", "name", "ligand_class", "smiles", "metal", "T", "I", "footnote", "solvent", "logK1", "error"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in records:
            lig = r["ligand_id"]
            w.writerow({**r, "name": re.sub(r"<[^>]+>", "", names.get(lig, "")),
                        "ligand_class": lig_class.get(lig, ""), "smiles": smiles.get(lig, "")})

    # feasibility gate: ligands with >=5 Ln at one condition
    for label, keyf in [("same T, I", lambda r: (r["T"], r["I"], r["solvent"])),
                        ("same T, I, footnote", lambda r: (r["T"], r["I"], r["solvent"], r["footnote"]))]:
        groups = defaultdict(lambda: defaultdict(list))
        for r in records:
            groups[(r["ligand_id"],) + keyf(r)][r["metal"]].append(r["logK1"])
        dup = [max(v) - min(v) for g in groups.values() for v in g.values() if len(v) > 1]
        print(f"\n[{label}] ligand-condition groups: {len(groups)}; repeated metal cells: {len(dup)}"
              + (f", max spread {max(dup):.2f}" if dup else ""))
        for k in (2, 5, 10, 14):
            ligs = {g[0] for g, m in groups.items() if len(m) >= k}
            names_u = {names.get(l, l).strip().lower() for l in ligs}
            print(f"  >= {k:2d} Ln: ligands {len(ligs):4d} | unique names {len(names_u):4d} | with molfile {len(ligs & has_mol):4d}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
