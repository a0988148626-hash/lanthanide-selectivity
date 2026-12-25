# Lanthanide selectivity for unseen ligands: code and results

Code, analysis rules and external test data for the manuscript
"Lanthanide Selectivity Prediction for Unseen Ligands: A Test beyond
Cross-Validation"
(Ryan Pan, ORCID 0009-0004-2839-6198).

## Contents
- `scripts/` - data parsing, models, checks and figures
- `rules_*.md` - analysis rules written before each stage (in Chinese; not publicly registered)
- `data/external/ligands.csv` - eight later ligands: SMILES, log K1 (La, Nd, Lu), medium, source DOI
- `verification_external.md` - how those values and structures were checked (in Chinese)
- `results/` - console logs and the external-ligand predictions
- `yttrium/` - added in 1.1.0: position of Y(III) among the lanthanides (scripts, console
  logs, and rules written before modelling, in Chinese)

NIST SRD 46 is **not** redistributed here, and neither are files holding its
values per ligand. The scripts below regenerate them.

## Data
Download `SRD 46 SQL.zip` from https://data.nist.gov/od/id/mds2-2154
(SHA-256 begins `141269bb` and ends `2d18`; compare with the value NIST
publishes) and extract its `.txt` and `.sql` files directly into
`data/extracted/`. See the README there for NIST's terms of use.

## Run
Developed with Python 3.14.6 on Windows. From this folder:

    pip install -r requirements.txt
    python -X utf8 scripts/load_srd46.py data/extracted data/processed
    python -X utf8 scripts/check_structures.py
    python -X utf8 scripts/pilot.py
    python -X utf8 scripts/posthoc.py        # chosen after seeing pilot results
    python -X utf8 scripts/noise.py
    python -X utf8 scripts/main_analysis.py
    python -X utf8 scripts/posthoc_lfer.py   # chosen after seeing main results
    python -X utf8 scripts/external.py
    python -X utf8 scripts/figures.py
    python -X utf8 yttrium/scripts/explore.py   # data counts, seen before the yttrium rules were written
    python -X utf8 yttrium/scripts/analysis.py
    python -X utf8 yttrium/scripts/posthoc.py   # chosen after seeing main results

`yttrium/scripts/analysis.py` writes `yttrium/results/predictions.csv`. That
file holds SRD 46 values per ligand, so it is not included here.

The usage lines inside the scripts refer to the author's local virtual
environment; the commands above are equivalent.

## Notes on the external set
- `rules_external.md` limits inclusion to open-access papers. The octapa values
  come from the abstract of a subscription article (doi:10.1021/ic502966m), and
  macropa values are as tabulated in later papers, not read from the 2009 original.
- Observed values were seen while collecting ligands; models were not changed.

## Licence
Code: MIT (see `LICENSE`). Literature values in `data/external/ligands.csv`
should be cited to their sources.

Archived on Zenodo: https://doi.org/10.5281/zenodo.25631177
