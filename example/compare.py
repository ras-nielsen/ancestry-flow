"""Print fitted estimates next to the simulation truth.

    python example/compare.py example/out/fit
"""

import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def rows(path):
    with open(path) as f:
        head = f.readline().rstrip("\n").split("\t")
        return [dict(zip(head, ln.rstrip("\n").split("\t"))) for ln in f]


prefix = sys.argv[1]
truth_ne = {r["deme"]: float(r["Ne"]) for r in rows(DATA / "truth_sizes.tsv")}
print("deme        true Ne   estimate   95% interval")
for r in rows(f"{prefix}_sizes.tsv"):
    print(f"{r['deme'] if r['deme'] != '-' else 'ancestral':<10}{truth_ne[r['deme'] if r['deme'] != '-' else 'ancestral']:>9.0f}"
          f"{float(r['Ne']):>11.0f}   {float(r['lo95']):.0f}-{float(r['hi95']):.0f}")
truth_m = {(r["to_deme"], r["from_deme"]): float(r["two_Nm"]) for r in rows(DATA / "truth_migration.tsv")}
print("\nedge (to<-from)   true 2Nm   estimate   95% interval")
for r in rows(f"{prefix}_migration.tsv"):
    t = truth_m[(r["to_deme"], r["from_deme"])]
    print(f"{r['to_deme']:>4} <- {r['from_deme']:<9}{t:>9.2f}{float(r['two_Nm']):>11.2f}   "
          f"{float(r['lo95']):.2f}-{float(r['hi95']):.2f}{'   barrier' if t < 1 else ''}")
