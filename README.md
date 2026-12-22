# Langton's λ in the many-state limit of cellular automata

Paper: [PAPER LINK]

All commands are run from the repository root.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                                   # 36 tests

# example: single-seed spreading, annealed model, 1D radius 1, 9 values of lambda
python src/spread.py --nbhd 1d3 --K --annealed --trials 2000 --T1d 1024 --lam 0.525 0.545 9 --out data/demo.csv.gz
python src/spread_analyze.py data/demo.csv.gz --mode fine --prefix demo --outdir figs
```

Use `--nbhd` with `1d3`, `1d5`, `vn` or `moore`; `--K 4096` runs hashed rules, `--K --annealed` the annealed model.

## Reproduce the results

```bash
./reproduce.sh
```

Runs every experiment in the paper, then the analysis, the tables and the paper build (single core, about 2 hours; each
command takes under 5 minutes, so individual lines can be run on their own). Outputs: `data/`, `figs/`, `paper/main.pdf`.

To rebuild only the tables and the paper from the stored data:

```bash
python src/make_paper_tables.py
cd paper && latexmk -pdf main.tex
```
