"""ancestry_flow.extract against tskit's own tmrca, read pair by pair."""

import msprime
import numpy as np

from ancestry_flow import extract


def _sim(tmp_path, ancient=False):
    d = msprime.Demography.island_model([2000, 3000, 1500], migration_rate=1e-4)
    samples = [msprime.SampleSet(3, population=k, ploidy=1) for k in range(3)]
    if ancient:
        samples.append(msprime.SampleSet(2, population=1, ploidy=1, time=800.0))
    ts = msprime.sim_ancestry(samples=samples, demography=d, sequence_length=2e6,
                              recombination_rate=1e-8, ploidy=1, random_seed=5)
    path = tmp_path / "t.trees"
    ts.dump(path)
    node = ts.samples()
    deme = np.array([ts.node(u).population for u in node])
    time = np.array([ts.node(u).time for u in node])
    return ts, path, node, deme, time


def _reference(ts, node, cell_of, gather, bin_edges, step, block):
    ua, va, slot, pa, _ = gather
    edges = np.concatenate([bin_edges, [np.inf]])
    positions = np.arange(step / 2.0, ts.sequence_length, step)
    out = np.zeros((len(pa), len(edges) - 1, int(positions[-1] // block) + 1), int)
    for x in positions:
        tree = ts.at(x)
        for u, v, s in zip(ua, va, slot):
            t = tree.tmrca(int(node[u]), int(node[v]))
            b = np.searchsorted(edges, t, side="right") - 1
            out[s, b, int(x // block)] += 1
    return out


def test_counts_match_tskit_tmrca(tmp_path):
    for ancient in (False, True):
        ts, path, node, deme, time = _sim(tmp_path, ancient)
        _, _, cell_of = extract._cells(deme, time)
        gather = extract._pair_gather(cell_of)
        bins = extract.model_bin_edges(20_000.0, 8, 3)
        got = extract.extract_file(path, node, bins, 20_000.0, 5e5, gather)
        want = _reference(ts, node, cell_of, gather, bins, 20_000.0, 5e5)
        np.testing.assert_array_equal(got, want)


def test_cli_writes_cells_and_pairs(tmp_path):
    ts, path, node, deme, time = _sim(tmp_path, ancient=True)
    with open(tmp_path / "s.tsv", "w") as f:
        f.write("node\tdeme\ttime\n")
        f.writelines(f"{u}\t{d}\t{t:g}\n" for u, d, t in zip(node, deme, time))
    extract.main(["--samples", str(tmp_path / "s.tsv"), "--trees", str(path),
                  "--t-spatial", "20000", "--epochs", "5000",
                  "--out", str(tmp_path / "c.npz"), "--block-mb", "0.5"])
    z = np.load(tmp_path / "c.npz")
    assert list(z["cell_deme"]) == [0, 1, 2, 1]
    assert list(z["cell_time"]) == [0, 0, 0, 800]
    assert len(z["pair_a"]) == 4 * 5 // 2
    assert 5000.0 in z["bin_edges"]
    n_hap_pairs = 3 + 3 + 3 + 1 + 9 * 3 + 6 * 3
    assert z["counts"].sum() == n_hap_pairs * 2000   # 2 Mb at the default 1 kb step


def test_min_time_leaves_out_young_bins():
    from ancestry_flow.grid_fit import kept_bins

    class _T:
        bin_edges = np.array([0.0, 150.0, 300.0, 600.0, 1200.0])

    class _S:
        time = _T()

    np.testing.assert_array_equal(kept_bins(_S(), 300.0), [0, 0, 1, 1, 1])
    np.testing.assert_array_equal(kept_bins(_S(), 0.0), [1, 1, 1, 1, 1])
