#!/usr/bin/env bash
# Simulate example ARGs, extract counts, fit, and compare with the truth.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out
python simulate.py                  # true ARGs + truth tables in data/ (~15 s)
python -m ancestry_flow.extract --samples data/samples.tsv \
    --trees data/chr1.trees --trees data/chr2.trees \
    --t-spatial 60000 --out out/counts.npz
python -m ancestry_flow.grid_fit --counts out/counts.npz --grid lattice:3x3 \
    --min-time 300 --out out/fit
python compare.py out/fit
