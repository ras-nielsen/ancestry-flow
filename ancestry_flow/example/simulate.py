"""Regenerate the example data: true ARGs on a 3x3 grid with a barrier.

Demes are numbered row * 3 + col. Migration (scaled, 2Nm) is 1 between
neighbours and 0.1 across the barrier between column 0 and column 1.
Lineages move backward from deme i to neighbour j at rate 2Nm / (2 Ne_i) per
generation; at T_SPATIAL all demes merge into one population of size sum(Ne).
Two diploids per deme; two chromosomes of 100 Mb.

    python example/simulate.py          # writes example/data/
"""

from pathlib import Path

import msprime
import numpy as np

OUT = Path(__file__).resolve().parent / "data"
ROWS = COLS = 3
NE = np.array([1000, 2000, 3000, 1500, 2500, 1000, 2000, 3000, 1500], float)
TWO_NM, TWO_NM_BARRIER = 1.0, 0.1
T_SPATIAL = 60_000.0
CHROM_BP, RECOMB = 100_000_000, 1e-8


def neighbours(k):
    r, c = divmod(k, COLS)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        if 0 <= r + dr < ROWS and 0 <= c + dc < COLS:
            yield (r + dr) * COLS + c + dc


def two_nm(i, j):
    crosses = {i % COLS, j % COLS} == {0, 1}
    return TWO_NM_BARRIER if crosses else TWO_NM


def demography():
    d = msprime.Demography()
    for k in range(ROWS * COLS):
        d.add_population(name=f"d{k}", initial_size=NE[k])
    d.add_population(name="anc", initial_size=NE.sum())
    for i in range(ROWS * COLS):
        for j in neighbours(i):
            d.set_migration_rate(source=f"d{i}", dest=f"d{j}", rate=two_nm(i, j) / (2 * NE[i]))
    d.add_population_split(time=T_SPATIAL, derived=[f"d{k}" for k in range(ROWS * COLS)],
                           ancestral="anc")
    return d


def main():
    OUT.mkdir(exist_ok=True)
    dem = demography()
    for c in (1, 2):
        ts = msprime.sim_ancestry(samples={f"d{k}": 2 for k in range(ROWS * COLS)},
                                  demography=dem, sequence_length=CHROM_BP,
                                  recombination_rate=RECOMB, random_seed=c)
        ts.dump(OUT / f"chr{c}.trees")
    with open(OUT / "samples.tsv", "w") as f:
        f.write("node\tdeme\ttime\n")
        for u in ts.samples():
            f.write(f"{u}\t{ts.node(u).population}\t0\n")
    with open(OUT / "truth_migration.tsv", "w") as f:
        f.write("to_deme\tfrom_deme\ttwo_Nm\n")
        for i in range(ROWS * COLS):
            for j in neighbours(i):
                f.write(f"{i}\t{j}\t{two_nm(i, j)}\n")
    with open(OUT / "truth_sizes.tsv", "w") as f:
        f.write("deme\tNe\n" + "".join(f"{k}\t{n:.0f}\n" for k, n in enumerate(NE)))
        f.write(f"ancestral\t{NE.sum():.0f}\n")


if __name__ == "__main__":
    main()
