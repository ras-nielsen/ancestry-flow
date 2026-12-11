# ancestry_flow

Estimates population sizes (Ne) and migration rates on a spatial grid of demes
from pairwise coalescence times read off ancestral recombination graphs (ARGs,
as tskit tree sequences, e.g. from SINGER, Relate or tsinfer+tsdate, or
simulated with msprime).

What can be estimated:

- Ne of every deme, constant or piecewise constant over epochs you choose, and
  the Ne of the ancestral population
- the scaled migration rate 2Nm on every directed edge between neighbouring
  demes, constant or per epoch
- or, instead of one rate per edge, migration from a distance kernel, from a
  free per-deme "conductance", or from measured covariates (covariates: not
  yet tested thoroughly)
- a colonisation front (origin, start time, speed, optional direction
  dependence; direction dependence: not yet tested thoroughly)
- several species on one grid with introgression in given time windows (not
  yet tested thoroughly)
- 95% confidence intervals

Ancient samples are supported. Grids are rectangular lattices, hexagon maps of
a real region (H3, below) or any graph you define.

## Contents

1. [Install](#install)
2. [Test the installation](#test-the-installation)
3. [Model and units](#model-and-units)
4. [Command-line workflow](#command-line-workflow): grid, samples, counts, fit
5. [Python API](#python-api): penalties, other migration models, colonisation
   fronts, several species, intervals
6. [Reference](#reference): `FitSpec` options, `fit`, fitted parameters
7. [Practical notes](#practical-notes)

## Install

Python ≥ 3.11.

```bash
git clone https://github.com/ras-nielsen/ancestry-flow.git
cd ancestry-flow/ancestry_flow
python -m venv ~/.venvs/ancestry_flow
~/.venvs/ancestry_flow/bin/pip install -e ".[dev]"
source ~/.venvs/ancestry_flow/bin/activate
```

On a machine with an NVIDIA GPU, also run `pip install -U "jax[cuda12]"`; JAX
then uses the GPU automatically. Large grids (more than about 50 demes) are
much faster on a GPU.

## Test the installation

```bash
python -m pytest tests/ -q -m "not slow"           # ~5 min
bash example/run_example.sh                        # ~7 min on a laptop CPU
```

`run_example.sh` simulates ARGs with msprime on a 3×3 grid (2 diploids per
deme, two 100-Mb chromosomes; 2Nm = 0.1 across a barrier between column 0 and
columns 1–2, 2Nm = 1 elsewhere), runs steps 3–4 of the workflow below and
prints the estimates next to the true values. Its files (`example/`) are a
template for your own runs.

## Model and units

- **Demes and grid.** Space is a set of demes (grid cells). Migration happens
  only between demes that are neighbours on the grid. Each deme has its own
  Ne; lineages in the same deme coalesce at rate 1/(2 Ne) per generation.
- **Time** is in generations before the present throughout (the units of the
  tree sequences). Convert with your generation time if needed.
- **`t_spatial`.** Older than `t_spatial`, all demes are merged into one
  ancestral population of size `N_anc`. Choose it older than any event you
  want to model; the spatial model only covers 0 to `t_spatial`.
- **Data.** For every pair of sample genomes, the time to their most recent
  common ancestor (TMRCA) is read along the genome and counted in time bins.
  Pairs are grouped by the deme (and sampling time) of their two genomes.
- **2Nm** on the edge j → i: 2 × Ne of deme i × the fraction of deme i's
  lineages whose parent is in deme j, per generation, backward in time (m is
  the forward-time fraction of deme i's individuals that are immigrants from
  j). Rates on i → j and j → i are separate parameters.
- **Epochs.** Ne and 2Nm can be made piecewise constant in time, with
  boundaries you give. Epoch 0 is the most recent.
- **Fit.** Parameters are chosen to make the predicted bin proportions of every
  pair of demes match the observed ones (composite likelihood).
- **Intervals.** 95% intervals come from the genome split into blocks
  (Godambe sandwich): blocks are treated as independent, which accounts for
  correlation between nearby positions and between pairs that share genomes.

## Command-line workflow

Four steps: (1) grid, (2) samples table, (3) counts from the tree sequences,
(4) fit.

### 1. Grid

**Rectangular lattice.** No file needed: give `--grid lattice:RxC` to the fit.
Demes are numbered `row * C + col` (row 0, col 0 is deme 0); each deme has up
to four neighbours (up, down, left, right). Distances are 1 between
neighbours.

**H3 hexagon map.** H3 is a global grid of hexagons
([h3geo.org](https://h3geo.org)) at fixed resolutions:

| resolution | distance between neighbouring centres | hexagon area |
|---|---|---|
| 0 | ~2,200 km | 4.4 million km² |
| 1 | ~840 km | 610,000 km² |
| 2 | ~320 km | 87,000 km² |
| 3 | ~120 km | 12,000 km² |

Each hexagon on land becomes a deme, and hexagons that share a side are
neighbours. Build the grid once:

```bash
python -m ancestry_flow.grid.build --res 1 --box=-20,60,-35,70 \
    --land-threshold 0.2 --barrier=-7.5,38.5,30,46.5 --out grid.npz
```

What the builder does, in order:

1. Takes every H3 hexagon of resolution `--res` whose centre lies in the
   region: `--box=lon_min,lon_max,lat_min,lat_max` (degrees; west and south
   negative), minus any `--cutout` rectangles (same format, repeatable).
   Without `--box`, `--region africa_eurasia` (default) or `--region global`.
2. Computes each hexagon's land fraction from 49 points inside it, on the
   Natural Earth 1:110m land map (included). Keeps hexagons with land fraction
   ≥ `--land-threshold` (default 0.5; lower it to keep islands and coasts).
3. Links hexagons that share a side.
4. Optional sea barriers: `--barrier=lon_min,lon_max,lat_min,lat_max[,gap_km]`
   removes a link if the shortest land-to-land line between the two hexagons
   crosses more than `gap_km` (default 20) of open water, and that water lies
   inside the box. Straits narrower than `gap_km` stay open. Repeatable.
5. `--cut-edge=lat1,lon1,lat2,lon2` removes the link between the hexagons
   containing the two points; `--keep-edge` (same format) protects a link from
   barrier removal. Repeatable. Use them where a hexagon has land on both
   shores of a sea.
6. Keeps only the largest connected set of hexagons (isolated islands are
   dropped and reported).

Each deme's area is the hexagon area × its land fraction; distances are
great-circle km between centres. The builder prints the number of demes, of
dropped hexagons and of links cut. The `.npz` holds `coords` (lat, lon of
centres), the neighbour lists, `distance`, `area`, `cell_ids` (H3 ids),
`land_fraction`, `coastal` and the cut links. Demes are numbered 0, 1, … in
the order of `coords`. To inspect it:

```python
from ancestry_flow.grid.build import load_grid_npz
grid, meta = load_grid_npz("grid.npz")
print(grid.n_cells, grid.coords[:5], grid.neighbours[:5], meta["cut_edges"])
```

**Any other graph** (Python only): give centre coordinates and neighbour lists.

```python
from ancestry_flow.grid import toy
grid = toy.from_neighbours(coords=[[0, 0], [1, 0], [2, 0]],
                           neighbours=[[1], [0, 2], [1]])
```

Neighbour lists must be symmetric; distances are Euclidean in the units of
`coords`. Fit such a grid through the Python API.

### 2. Samples table

Tab-separated, with a header: the tskit sample node id (one per haploid
genome, so two rows per diploid), its deme, and optionally its age in
generations (default 0).

```
node    deme    time
0       0       0
1       0       0
2       4       1200
3       4       1200
```

Genomes with the same deme and age form one group; every pair of groups, and
every group with itself (needs at least two genomes), gives one row of data.
An ancient genome must have its own age as `time`.

For an H3 grid, assign demes from coordinates:

```bash
python -m ancestry_flow.grid.assign --table samples_latlon.tsv \
    --grid grid.npz --out samples_demes.tsv
```

The input needs columns `sample`, `latitude`, `longitude` (other columns are
copied). The output adds `deme` and `snapped_km`. A sample outside every kept
hexagon (e.g. on a coast that was dropped) is moved to the nearest deme if it
is within `--max-snap-km` (default 900); `--no-snap` refuses instead. Then
build the samples table from the node ids and the `deme` column.

### 3. Counts from the tree sequences

```bash
python -m ancestry_flow.extract --samples samples.tsv \
    --trees chr1.trees --trees chr2.trees \
    --t-spatial 60000 --out counts.npz
```

| option | default | meaning |
|---|---|---|
| `--trees` | required | one tree sequence per chromosome, repeated. A quoted glob (`--trees "chr1_draw*.trees"`) is read as posterior ARG samples of the same chromosome and pooled. |
| `--t-spatial` | required | generations; see [Model and units](#model-and-units) |
| `--n-bins` | 15 | time bins younger than `t_spatial`: the first covers 0 to `t_spatial`/400, the others are evenly spaced on a log scale up to `t_spatial` |
| `--n-anc-bins` | 4 | bins between `t_spatial` and 10 × `t_spatial`, log-spaced; one more covers everything older |
| `--epochs` | none | comma-separated epoch boundaries in generations, e.g. `5000,20000`; added as bin edges, and the fit then estimates Ne and 2Nm separately in each epoch |
| `--step` | 1000 | bp between the positions at which TMRCAs are read |
| `--block-mb` | 5 | genome block length (Mb) for intervals |

The output holds the counts (group pairs × bins × blocks), the bin edges,
`t_spatial`, the epochs and the groups.

### 4. Fit

```bash
python -m ancestry_flow.grid_fit --counts counts.npz --grid lattice:3x3 \
    --min-time 300 --out fit
```

`--grid` is `lattice:RxC` or a grid `.npz`. Demes in the samples table must
exist on the grid.

| option | default | meaning |
|---|---|---|
| `--min-time` | 0 | leave out time bins younger than this (generations); see below |
| `--smooth-ne` | 0 | penalty weight on differences in log Ne between neighbouring demes; see [Penalties](#penalties) |
| `--steps` | 2000 | time steps between 0 and `t_spatial`; more is more accurate and slower. Increase it if the fit warns that lineages leave their deme too often within a step |
| `--starts` | 4 | optimizer starts (different starting migration levels); the best is kept |
| `--cap` | 100 | upper bound on 2Nm |
| `--max-iter` | 3000 | iterations per start |
| `--no-ci` | off | skip the intervals |

What is estimated: Ne of every deme (per epoch), the ancestral Ne and 2Nm on
every directed edge (per epoch). Ne is bounded to 10–10⁸. After the starts, a
second pass restarts any edge whose rate went to near zero from the median
rate and keeps the result if it fits better.

Output:

- `fit_sizes.tsv`: `epoch`, `deme`, `Ne`, `lo95`, `hi95`; last row is the
  ancestral population.
- `fit_migration.tsv`: `epoch`, `to_deme` (i), `from_deme` (j), `two_Nm`,
  `lo95`, `hi95`, for the edge j → i as defined above.
- `fit.npz`: all estimates on the log scale (`N`, `N_anc`, `log_two_Nm`) and
  the criterion; read with `ancestry_flow.fit.pipeline.load_fit`.

Intervals are computed when there are at least 10 genome blocks; a warning is
printed when there are fewer blocks than parameters, and the intervals are
then too narrow.

**`--min-time`.** Counts in the youngest bins come from a few long shared
segments and are very noisy. Set `--min-time` a few times smaller than the
youngest time you want to estimate (the example uses 300); the fit and the
intervals then use only the older bins.

## Python API

### Setup

All models are run from a counts file and a grid as follows.

```python
from ancestry_flow.config.device import Precision, configure
configure(Precision.development())      # 64-bit floats; call before anything else

import numpy as np
import jax.numpy as jnp
from ancestry_flow.grid_fit import load_grid, build_model, kept_bins

grid = load_grid("lattice:3x3")          # or "grid.npz", or a Grid object
scen, basis, counts, pa, pb = build_model(grid, "counts.npz", n_steps=200)
tot = counts.sum(axis=2)                 # (group pairs, bins), summed over blocks
obs = jnp.asarray(tot / tot.sum(axis=1, keepdims=True))
```

`n_steps` is the number of time steps between 0 and `t_spatial`. Run time
grows in proportion to it; refit with twice as many to check that the
estimates do not change (see also [Time steps](#time-steps)).

`scen` holds the grid, the time steps and the sample groups; `basis` is the
time structure of Ne (one value, or one per epoch); `scen.edge_migration` is
the per-edge migration model. Each model below is a `FitSpec`
([reference](#fitspec-options)).

### Per-edge migration (the command-line model)

```python
from ancestry_flow.grid_fit import fit_grid, godambe_intervals, write_tables
theta, spec, criterion = fit_grid(scen, basis, counts, pa, pb,
                                  min_time=300, smooth_ne=0.01)
ci = godambe_intervals(spec, theta, counts)
write_tables("fit", scen, theta, ci)     # fit_sizes.tsv, fit_migration.tsv
```

### Penalties

Penalties pull parameters towards smooth patterns where the data are weak.
Each is a sum of squares multiplied by a weight you set in
`FitSpec(penalty_weights={name: weight})` (or `--smooth-ne` / `smooth_ne=` for
the first one in the per-edge fit). Weights are on the scale of the data term,
which is the sum over group pairs of the Kullback–Leibler divergence between
observed and predicted bin proportions.

| name | acts on | penalty | use with |
|---|---|---|---|
| `laplacian_space` | log Ne | Σ over neighbouring demes i, j and time coefficients of (log Ne_i − log Ne_j)² | any model with `fit_size=True` |
| `rw_time` | log Ne | Σ over demes of squared second differences of log Ne across time coefficients | Ne per time bin (`time_basis.bin_resolution`); not with epochs |
| `conductance_space` | log conductance | as `laplacian_space`, on the per-deme conductance | `fit_dispersal=True` with free conductance |
| `conductance_ridge` | log conductance | Σ c², pulls conductance towards uniform | same |
| `rate_time` | log colonisation rate | squared second differences over time | `ColonizationRate(front=False)` |

Applied automatically: `sampled_deme_exists` (default weight 10) with a
colonisation front, zero unless a sampled deme would not yet exist at its
sampling time; and the priors of the calibration options (`mu_prior`,
`bin_cal_rw`, `bin_cal_ridge`, `class_dilation_ridge`). Give a weight to
override any of them.

Choosing a weight: fit independent halves of the data (e.g. odd and even
chromosomes, extracted into two counts files) with a range of weights (e.g.
0, 0.001, 0.01, 0.1, 1) and take the smallest at which the two fitted maps
agree.

Intervals with penalties: `godambe_intervals` includes the `smooth_ne` penalty.
For other models pass the penalty to `godambe` ([Intervals](#intervals)).

### Migration from a distance kernel

Migration between neighbouring demes is set by a decreasing function κ of
their distance d_ij, an overall level `rate`, and a per-deme value `c`
("conductance"). Backward in time, a lineage in deme i moves to neighbour j at

    m_ij = rate × κ(d_ij) × (N_j / N_i) × exp(c_j − c_i)   per generation.

So lineages move preferentially towards large demes with high c, and a deme
with low c draws a larger fraction of its lineages from its neighbours. Only
differences in c matter: adding a constant to every c changes nothing (the
`conductance_ridge` penalty fixes the level at mean 0).

```python
from ancestry_flow.fit.pipeline import FitSpec, fit
from ancestry_flow.params.dispersal import DispersalParameterisation, MixtureKernel

disp = DispersalParameterisation.build(grid, basis)   # or kernel=MixtureKernel(scale=...)
spec = FitSpec(scenario=scen, basis=basis, pairs=(pa, pb),
               fit_size=True, fit_anc_size=True,
               fit_dispersal=True, dispersal=disp,
               penalty_weights={"laplacian_space": 0.01, "conductance_ridge": 0.01},
               bin_weights=kept_bins(scen, 300))
theta, _ = fit(spec, obs, n_starts=4, n_steps=3000)
```

The conductance estimates depend on the penalty weights: a larger
`conductance_ridge`, or `conductance_space`, pulls c towards 0 and moves the
differences into Ne.

`MixtureKernel(scale, tail_weight=1e-3, tail_exponent=2)`: κ(d) = (1 − w)
exp(−d/scale) + w (1 + d/scale)^(−exponent), so that distant demes stay
reachable. `scale` defaults to the median neighbour distance, in grid units
(km on H3 grids). Set `fit_conductance=False` for uniform conductance
(kernel only). The overall level and the kernel scale cannot both be
estimated; the scale is held fixed unless `fit_kernel_scale=True`.

### Migration from measured covariates

Replaces the free conductance by `c_i = Σ_k β_k x_ik` for covariates `x` you
give per deme (elevation, habitat, …); only the coefficients β are estimated.

```python
from ancestry_flow.params.dispersal import ConductanceCovariates
from ancestry_flow.grid import covariates as cv

elevation = ...                                   # one number per deme, shape (K,)
cc = ConductanceCovariates(values=cv.stack_pixels(grid, elevation))
spec = FitSpec(scenario=scen, basis=basis, pairs=(pa, pb),
               fit_size=True, fit_anc_size=True,
               fit_dispersal=True, dispersal=DispersalParameterisation.build(grid, basis),
               conductance_covariates=cc, bin_weights=kept_bins(scen, 300))
theta, _ = fit(spec, obs, n_starts=4, n_steps=3000)
theta["cov_beta"]                                 # one coefficient per covariate
```

`stack_pixels` takes several covariates, each of shape `(K,)` (constant in
time) or `(T+1, K)` (one row per time step, `scen.time.n_steps + 1` rows; all
covariates must have the same shape). Standardise covariates (mean 0, sd 1).
`ConductanceCovariates(..., link="linear", offset=np.ones(K))` makes the
covariates add instead of multiply (the offset is required): exp(c_j − c_i)
above is then replaced by (c_i + c_j) / (2 c_i).

> **Not yet tested thoroughly** on simulated ARGs.

### Colonisation front

Demes are empty until a front starting from an origin deme reaches them; an
empty deme has no lineages and no coalescence. The front leaves the origin at
time `t_start` (generations ago) and travels at constant `speed` (grid
distance units per generation, km on H3 grids) along the cheapest path on the
grid. A deme's arrival time is `t_start − (path length) / speed`. Migration is
per edge (or a kernel) as above.

```python
from ancestry_flow.params.colonization import ColonizationRate
from ancestry_flow.grid import covariates as cv

col = ColonizationRate.build(grid, scen.time, basis, origin=0)   # origin: a deme number
spec = FitSpec(scenario=scen, basis=basis, pairs=(pa, pb),
               fit_size=True, fit_anc_size=True, colonization=col,
               edge_migration=scen.edge_migration,
               bin_weights=kept_bins(scen, 300))
theta, _ = fit(spec, obs, n_starts=4, n_steps=3000)
speed = np.exp(theta["lam"][0])
t_start = np.exp(theta["lam"][1]) * scen.time.t_spatial
arrival = col.front_arrival(theta["lam"], theta.get("beta"))     # per deme, generations ago
```

Direction and terrain: pass edge covariates and the cost of crossing edge ij
becomes `distance × exp(−β·x_ij)` (positive β: faster along edges with large
x). Covariates are one value per link, in the order of
`ancestry_flow.regularize.penalties.edge_list(grid)`:

```python
cov = cv.stack(grid, cv.axis_orientation(grid))      # north–south vs east–west speed
cov = cv.stack(grid, cv.pixel_average(grid, elevation))  # from a per-deme covariate
col = ColonizationRate.build(grid, scen.time, basis, origin=0, covariates=cov)
```

With `axis_orientation`, `exp(β)` is the ratio of speed along rows to speed
along columns (on H3 grids: north–south to east–west). Every sampled deme must
exist at its sampling time; a penalty enforces this. The front is fitted best
with the time grid cut at the arrival times, which is on by default for a
front with per-edge migration (`substep="auto"`). With epochs this is not
available: set `substep=False`. The path lengths are computed with `n_relax`
(default 40) relaxation sweeps, which must exceed the largest number of links
on a shortest path from the origin; pass `n_relax=` to `ColonizationRate.build`
for large grids. `ColonizationRate(front=False)` instead lets the rate of
spread vary between time bins (use the `rate_time` penalty).

> **Not yet tested thoroughly** on simulated ARGs: edge covariates (direction,
terrain) and `ColonizationRate(front=False)`.

### Several species and introgression

> **Not yet tested thoroughly.** With colonisation fronts, run many starts.
Confidence intervals are not reliable for this model: parameters that the
data hardly determine (e.g. migration in a species with few samples) make
most intervals infinite.

Species share the grid; each grid deme holds one deme per species. Demes of
species s are numbered `s × K + d` (K demes per species, d the grid deme).
Lineages move between species only during contact windows you give, at an
estimated rate. Older than `t_spatial` (here: the species split) all demes
merge.

1. In the samples table give each genome deme `s × K + d`.
2. Extract with the window ends and extinction times as `--epochs`, so they
   are time-step boundaries.
3. Fit:

```python
from ancestry_flow.config.device import Precision, configure
configure(Precision.development())
import numpy as np, jax.numpy as jnp
from ancestry_flow.grid import toy
from ancestry_flow.grid_fit import load_grid, build_model, kept_bins
from ancestry_flow.params.species import SpeciesEdgeMigration, MultiColonization
from ancestry_flow.params.colonization import ColonizationRate
from ancestry_flow.params.time_basis import TimeBasis
from ancestry_flow.fit.pipeline import FitSpec, make_objective
from ancestry_flow.fit.optimize import fit_lbfgs

base = load_grid("lattice:3x3")
K, k = base.n_cells, 2                                  # 2 species
scen, _, counts, pa, pb = build_model(toy.stack_species(base, k), "counts.npz",
                                      n_steps=200)
# one Ne per deme (the --epochs only place the window ends on step boundaries)
basis = TimeBasis(np.ones((scen.time.n_steps + 1, 1)), "constant")
# forward-in-time gene flow from species 1 into species 0 between 2000 and 5000 generations ago
em = SpeciesEdgeMigration.build(base, k, scen.time, windows=[(1, 0, 2000.0, 5000.0)])
# optional: one colonisation front per species; species 1 absent after 2000 generations ago
mc = MultiColonization(
    species=(ColonizationRate.build(base, scen.time, basis, origin=0),
             ColonizationRate.build(base, scen.time, basis, origin=8)),
    extinction=(None, 2000.0))
spec = FitSpec(scenario=scen, basis=basis, pairs=(pa, pb), fit_size=True,
               fit_anc_size=True, edge_migration=em, colonization=mc, substep=False,
               bin_weights=kept_bins(scen, 300))
tot = counts.sum(axis=2)
obj = make_objective(spec, jnp.asarray(tot / tot.sum(1, keepdims=True)))
start = {"N": jnp.full((basis.n_coef, k * K), np.log(1e4)),
         "N_anc": jnp.asarray(np.log(1e5)),
         "lam": jnp.asarray([mc.species[0].front_params(speed=1e-3, t_start=40000.0),
                             mc.species[1].front_params(speed=1e-3, t_start=50000.0)]),
         "log_two_Nm": em.zero_rates(1.0)}
n = em.n_params()
bounds = ({"N": np.full((basis.n_coef, k * K), np.log(10.0)), "N_anc": np.log(10.0),
           "lam": np.full((k, 2), -np.inf), "log_two_Nm": np.full(n, -np.inf)},
          {"N": np.full((basis.n_coef, k * K), np.log(1e8)), "N_anc": np.log(1e9),
           "lam": np.full((k, 2), np.inf), "log_two_Nm": np.full(n, np.log(100.0))})
theta = fit_lbfgs(obj, start, max_iter=3000, bounds=bounds).params
```

`theta["log_two_Nm"]` holds, in order, the within-species edge rates of
species 0, then species 1, …, then one log rate per window. A window
`(donor, recipient, t_lo, t_hi)` is forward-in-time gene flow donor →
recipient; its rate r gives a per-generation probability exp(r) / (2 Ne of
the recipient deme) that a recipient lineage's parent is in the donor species.
Without `colonization`, all species occupy all demes at all times. `fit`
cannot build starts for several fronts: run from several starting values
(vary `start`) and keep the lowest `float(obj(theta).total)`; give species'
front starts in `front_params` (speed in grid units per generation, start in
generations ago). Without fronts, `fit(spec, obs)` can be used as for the
other models.

### Time steps

A lineage moves at most once per time step, so with small demes and high
migration the steps must be short. `fit` warns when, at the fitted
parameters, a lineage leaves its deme with chance above 0.2 within a step.
Then refit with each step split into equal parts:

```python
import dataclasses
from ancestry_flow.fit.pipeline import suggest_split_steps
spec = dataclasses.replace(spec, split_steps=suggest_split_steps(spec, theta))
theta, _ = fit(spec, obs)
```

`suggest_split_steps(spec, theta, target=0.1)` gives each step enough parts
that the chance of leaving within one part is at most `target`. Run time grows
with the total number of parts.

### Calibration options

> **Not yet tested thoroughly.**

| option | estimates |
|---|---|
| `fit_time_dilation=True` | one factor rescaling all coalescence times (an error in the mutation rate or generation time), with a prior of sd log(1.15) |
| `fit_class_dilation=True, pair_classes=` | an extra factor per class of pairs (e.g. pairs involving genomes from a different data source); `pair_classes` gives a class (0 = reference) per group pair |
| `bin_calibration=True` | one weight per time bin shared by all pairs. Trades off against Ne changes common to all demes; use only as a sensitivity check |

### Intervals

```python
from ancestry_flow.fit.pipeline import make_predictor, make_objective
from ancestry_flow.fit.uncertainty import equal_pair_totals, godambe, intervals

w = np.asarray(spec.bin_weights)                     # omit the weighting if bin_weights is None
predict = lambda th: (lambda p: p / p.sum(-1, keepdims=True))(make_predictor(spec)(th) * w)
blocks = np.moveaxis(counts, 2, 0) * w               # (blocks, group pairs, bins)
blocks = equal_pair_totals(blocks)                   # the fit weights every group pair equally
obj = make_objective(spec, obs)
penalty = lambda th: sum(obj(th).penalties.values())  # omit if no penalties
sand = godambe(predict, theta, blocks, penalty=penalty,
               penalty_scale=float(blocks.sum(axis=(0, 2)).mean()))
ci = intervals(theta, sand)          # ci["point"], ci["lo"], ci["hi"]
```

Intervals are given for the flattened parameter vector (keys of `theta` in
alphabetical order, each array flattened), transformed with `exp`, i.e. on the
natural scale for the log parameters. Pass `free=` (a boolean mask over that
vector) to leave out parameters that are fixed or unused.

## Reference

### FitSpec options

`ancestry_flow.fit.pipeline.FitSpec(scenario, basis, pairs, ...)`:

| option | default | meaning |
|---|---|---|
| `fit_size` | False | estimate Ne per deme (per coefficient of `basis`) |
| `fit_anc_size` | False | estimate the ancestral Ne |
| `edge_migration` | None | per-edge 2Nm: `scen.edge_migration` (one set per epoch with `--epochs`), or `params.species.SpeciesEdgeMigration` |
| `fit_dispersal`, `dispersal` | False, None | kernel migration (`DispersalParameterisation`) |
| `fit_conductance` | True | free per-deme conductance with the kernel |
| `conductance_covariates` | None | `ConductanceCovariates`, replaces the free conductance |
| `fit_kernel_scale`, `kernel_scale` | False, 0.0 | estimate the log kernel scale (start value `kernel_scale`) |
| `colonization` | None | `ColonizationRate` or `MultiColonization` |
| `penalty_weights` | {} | see [Penalties](#penalties) |
| `bin_weights` | None | 1/0 per time bin to keep/leave out; `kept_bins(scen, min_time)` |
| `fit_time_dilation`, `fit_class_dilation`, `pair_classes`, `bin_calibration` | off | [calibration options](#calibration-options) |
| `substep` | "auto" | cut the time grid at the front's arrival times (front + per-edge migration) |
| `split_steps` | 1 | split each time step (an int, or one int per step) into equal parts for coalescence and migration; see [Setup](#setup) |

Time structure of Ne (`basis`): from `build_model` (constant, or one value per
epoch); or `ancestry_flow.params.time_basis.bin_resolution(scen.time)` (one
value per time bin, use with `rw_time`) or `spline(scen.time, n_coef=10)`
(smooth curve).

`ancestry_flow.fit.pipeline.fit(spec, obs, n_starts=4, n_steps=1200,
bounds=None, protocol="auto", start="data")`: `n_starts` starts, best kept;
`n_steps` optimizer iterations per start (not time steps). With `start="data"` the starts are taken
from the data: Ne of each deme is half the mean coalescence time of its
within-deme pairs, migration starts at 2Nm = 1, 0.25 and 4 to a neighbour
(cycled over the starts), and a front starts at 0.6, 0.3 and 0.9 ×
`t_spatial`, reaching the farthest deme at the present; from the fourth start
on Ne is jittered. `start="random"` uses random starts instead. `bounds =
(lower, upper)`, two dicts with the keys of `theta`; by default Ne is kept
between 10 and 1e8, ancestral Ne between 10 and 1e9, 2Nm below 100,
conductance within ±5, and the front start no older than `t_spatial`
(`bounds=False` for none). `protocol="joint"` fits all parameters together,
`"blocks"` (used for a front without sub-stepping) alternates between the
front and the rest. Returns `(theta, results)`. Save with
`pipeline.save_fit(path, theta)`. Warns when the time steps are too long
([Time steps](#time-steps)).

### Fitted parameters (`theta`)

| key | shape | meaning |
|---|---|---|
| `N` | (time coefficients, K) | log Ne per deme |
| `N_anc` | () | log ancestral Ne |
| `log_two_Nm` | (K, s) or (epochs, K, s) | log 2Nm; `[i, a]` is the edge from deme `em.stencil.idx[i, a]` to deme i, used where `em.moves()` is True; use `write_tables` to list them |
| `migration_rate` | () | log `rate` (kernel); the rate to a neighbour at distance d is `rate × κ(d)` before the N and c factors |
| `c` | (time coefficients, K) | log conductance per deme (kernel) |
| `cov_beta` | (covariates,) | migration covariate coefficients |
| `lam` | (2,) or (species, 2) | front: log speed, log(t_start / t_spatial) |
| `beta` | (covariates,) | colonisation covariate coefficients |
| `log_time_dilation`, `log_class_dilation`, `log_bin_cal` | | calibration options |

## Practical notes

- Intervals need more genome blocks than parameters. Use 5-Mb blocks or
  longer; shorter blocks give intervals that are too narrow.
- Memory and time grow with K² × number of time steps; use a GPU for more
  than about 50 demes, and fewer `--steps` for quick trial runs.
- Run several starts and check that the best criteria agree; if they differ,
  increase `--starts` / `n_starts`.

## License

MIT
