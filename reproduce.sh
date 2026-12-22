#!/usr/bin/env bash
# Re-runs every experiment reported in paper/main.tex. Run from the repository root.
# Single core, about 3 hours in total. Each command was kept under 5 minutes, which is why the fine grids are split in chunks
# (the analysis merges them automatically).
set -e
S="python src/spread.py"

# --- K scan, 1D radius 1 (Table 6, Figure 3) ---
$S --nbhd 1d3 --K 4096 256 --annealed --trials 2000 --T1d 1024 --lam 0.30 0.60 16 --out data/kdep_1d3_a.csv.gz
$S --nbhd 1d3 --K 64 16 --trials 2000 --T1d 1024 --lam 0.30 0.60 16 --out data/kdep_1d3_b.csv.gz
$S --nbhd 1d3 --K 4 2 --trials 1500 --T1d 1024 --lam 0.30 0.60 16 --out data/kdep_1d3_c.csv.gz

# --- K scan, 2D von Neumann (Table 7, Figure 4) ---
$S --nbhd vn --K 4096 --annealed --trials 1500 --T2d 512 --ncap 5000 --lam 0.14 0.32 7 --out data/kdep2_vn_a.csv.gz
$S --nbhd vn --K 256 --trials 1500 --T2d 512 --ncap 5000 --lam 0.14 0.32 7 --out data/kdep2_vn_b.csv.gz
$S --nbhd vn --K 64 --trials 1500 --T2d 512 --ncap 5000 --lam 0.14 0.32 7 --out data/kdep2_vn_c.csv.gz
$S --nbhd vn --K 16 --trials 1500 --T2d 512 --ncap 5000 --lam 0.14 0.32 7 --out data/kdep2_vn_d.csv.gz
$S --nbhd vn --K 4 --trials 1500 --T2d 512 --ncap 5000 --lam 0.14 0.32 7 --out data/kdep2_vn_e.csv.gz

# --- Fine grids: annealed (with spatial spread, --r2) and hashed K=4096 (Tables 2-4, Figures 1-2) ---
$S --nbhd 1d3 --K --annealed --trials 10000 --T1d 2048 --lam 0.525 0.545 9 --r2 --out data/fine_1d3_ann.csv.gz
$S --nbhd 1d3 --K 4096 --trials 6000 --T1d 2048 --lam 0.525 0.5325 4 --out data/fine_1d3_h1.csv.gz
$S --nbhd 1d3 --K 4096 --trials 6000 --T1d 2048 --lam 0.535 0.545 5 --out data/fine_1d3_h2.csv.gz
$S --nbhd 1d5 --K --annealed --trials 5000 --T1d 1024 --lam 0.340 0.365 11 --r2 --out data/fine_1d5_ann.csv.gz
$S --nbhd 1d5 --K 4096 --trials 3000 --T1d 1024 --lam 0.340 0.365 11 --out data/fine_1d5_h.csv.gz
$S --nbhd vn --K --annealed --trials 3000 --T2d 512 --ncap 5000 --lam 0.260 0.280 9 --r2 --out data/fine_vn_ann.csv.gz
$S --nbhd vn --K 4096 --trials 2000 --T2d 512 --ncap 5000 --lam 0.260 0.270 5 --out data/fine_vn_h1.csv.gz
$S --nbhd vn --K 4096 --trials 2000 --T2d 512 --ncap 5000 --lam 0.2725 0.280 4 --out data/fine_vn_h2.csv.gz
$S --nbhd moore --K --annealed --trials 2000 --T2d 512 --ncap 3000 --lam 0.150 0.170 9 --r2 --out data/fine_moore_ann.csv.gz
$S --nbhd moore --K 4096 --trials 1500 --T2d 512 --ncap 3000 --lam 0.1300 0.1375 4 --out data/fine_moore_h0a.csv.gz
$S --nbhd moore --K 4096 --trials 1500 --T2d 512 --ncap 3000 --lam 0.1400 0.1475 4 --out data/fine_moore_h0b.csv.gz
$S --nbhd moore --K 4096 --trials 1500 --T2d 512 --ncap 3000 --lam 0.150 0.160 5 --out data/fine_moore_h1.csv.gz
$S --nbhd moore --K 4096 --trials 1500 --T2d 512 --ncap 3000 --lam 0.1625 0.165 2 --out data/fine_moore_h2.csv.gz
$S --nbhd moore --K 4096 --trials 1500 --T2d 512 --ncap 3000 --lam 0.1675 0.170 2 --out data/fine_moore_h3.csv.gz
$S --nbhd moore --K 4096 --trials 6000 --T2d 512 --ncap 3000 --seed 1 --lam 0.1400 0.1550 7 --out data/fine_moore_h4a.csv.gz   # extra trials
$S --nbhd moore --K 4096 --trials 3000 --T2d 512 --ncap 3000 --seed 1 --lam 0.1575 0.1625 3 --out data/fine_moore_h4b.csv.gz

# --- K check (Table 7), up to K = 2^24 ---
for s in 5 6 7; do python src/kcheck.py --seed $s --out data/kcheck_1d3_s$s.csv; done
for s in 5 6 7; do python src/kcheck.py --nbhd vn --lam 0.2725 --trials 1500 --T 512 --ncap 5000 --seed $s --out data/kcheck_vn_s$s.csv; done

# --- Persistent structures (Tables 10-11), mover and launch tests (Tables 12-13) ---
python src/structures.py --lam 0.40 --trials 400 --T 300 --out data/structures.csv
python src/structures.py --lam 0.40 --K 4 16 64 256 --trials 300 --T 1000 --out data/structures_T1000.csv
for l in 15 20 25; do python src/structures.py --nbhd vn --lam 0.$l --K 4 16 64 256 --trials 500 --T 300 --out data/structures_vn_l0$l.csv; done
for c in 500 8000; do python src/structures.py --nbhd vn --lam 0.20 --K 4 16 --trials 500 --T 300 --cap $c --out data/structures_vn_l020_cap$c.csv; done
for l in 12 14; do python src/structures.py --nbhd moore --lam 0.$l --K 4 16 64 256 --trials 500 --T 300 --out data/structures_moore_l0$l.csv; done
python src/structures.py --K 1024 4096 --trials 4000 --T 300 --out data/structures_largeK.csv
python src/glider_stats.py --out data/glider_stats.csv
python src/glider_stats.py --K 1024 4096 --trials 4000 --out data/glider_stats_largeK.csv
python src/mover_test.py --out data/mover_test.csv
python src/launch_test.py --out data/launch_test.csv   # needs data/mover_test.csv

# --- Order parameter (Table 4); annealed, periodic lattices ---
python src/dense.py --nbhd 1d3 --reps 4
python src/dense.py --nbhd 1d5 --reps 3
python src/dense.py --nbhd vn --reps 4
python src/dense.py --nbhd moore --reps 3

# --- Analysis, tables, paper ---
python src/spread_analyze.py data/kdep_1d3_*.csv.gz --mode kdep --prefix kdep_1d3
python src/spread_analyze.py data/kdep2_vn_*.csv.gz --mode kdep --prefix kdep2_vn
for p in 1d3 1d5 vn moore; do python src/spread_analyze.py data/fine_${p}_*.csv.gz --mode fine --prefix fine_$p; done
python src/robustness.py > figs/robustness.txt        # also writes figs/robustness.csv
python src/spatial.py                                  # writes figs/spatial_*.pdf and figs/spatial_summary.csv
python src/extrapolate.py                              # writes figs/extrapolation_summary.csv
python src/make_paper_tables.py
cp figs/fine_1d3_1d3.pdf figs/spatial_1d3.pdf figs/kdep_1d3_1d3.pdf figs/kdep2_vn_vn.pdf paper/
(cd paper && latexmk -pdf -interaction=nonstopmode main.tex)
