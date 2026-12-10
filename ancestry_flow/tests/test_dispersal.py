"""Dispersal field parameterisation."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ancestry_flow.grid import toy
from ancestry_flow.model.time_grid import build_time_grid, geometric_bin_edges
from ancestry_flow.model.transition import backward_matrix_sparse
from ancestry_flow.params import dispersal as dsp
from ancestry_flow.params import time_basis as tb


@pytest.fixture
def setup():
    grid = toy.lattice(4)
    time = build_time_grid(
        bin_edges=geometric_bin_edges(20_000.0, 10, 4e6, 4),
        t_spatial=20_000.0, generation_time=1.0,
        dt_max=20_000.0 / 40,
        anc_steps_per_bin=max(1, round(15 / 4)),
    )
    basis = tb.bin_resolution(time)
    return grid, time, basis, dsp.DispersalParameterisation.build(grid, basis)


def test_shapes_and_masking(setup):
    grid, time, basis, par = setup
    log_D = par.to_log_D(par.zero_coefficients(), time.dt)
    assert log_D.shape == (time.n_steps, grid.n_cells, par.stencil.width)
    masked = np.asarray(log_D)[:, ~par.stencil.mask]
    assert np.all(masked <= -600.0), "padded stencil slots must be effectively -inf"


def test_uniform_conductance_gives_distance_only_dispersal(setup):
    grid, time, basis, par = setup
    log_D = np.asarray(par.to_log_D(par.zero_coefficients(), time.dt))

    # The field is a rate, so off-diagonal entries carry log(dt). With the step
    # length removed, what remains must depend on distance alone.
    step = np.log(np.asarray(time.dt))[:, None, None]
    moved = (~par.self_slot() & par.stencil.mask)[None]
    rate = np.where(moved, log_D - step, log_D)
    keep = np.broadcast_to(par.stencil.mask[None], log_D.shape)
    assert np.allclose(rate[0][keep[0]], rate[-1][keep[-1]])
    for i in range(grid.n_cells):
        for a in range(par.stencil.width):
            for c in range(par.stencil.width):
                if par.stencil.mask[i, a] and par.stencil.mask[i, c]:
                    if np.isclose(par.stencil_distance[i, a], par.stencil_distance[i, c]):
                        assert np.isclose(log_D[0, i, a], log_D[0, i, c])


def test_conductance_enters_symmetrically(setup):
    """A poorly connected pixel is hard to enter as well as hard to leave
    (asymmetry is only expressible through the covariate term)."""
    grid, time, basis, par = setup
    coef = np.zeros((basis.n_coef, grid.n_cells))
    coef[:, 5] = -3.0  # pixel 5 poorly connected
    log_D = np.asarray(par.to_log_D(jnp.asarray(coef), time.dt))

    st = par.stencil
    # find a neighbour of 5, then compare 5->nb and nb->5
    nb = next(int(j) for a, j in enumerate(st.idx[5]) if st.mask[5, a] and j != 5)
    a_in = next(a for a, j in enumerate(st.idx[5]) if j == nb)
    a_out = next(a for a, j in enumerate(st.idx[nb]) if j == 5)
    assert np.isclose(log_D[0, 5, a_in], log_D[0, nb, a_out])


def test_low_conductance_suppresses_ancestry_flow(setup):
    """A low-conductance pixel is rarely an ancestral source."""
    grid, time, basis, par = setup
    log_N = jnp.zeros(grid.n_cells)

    base = par.to_log_D(par.zero_coefficients(), time.dt)
    w_base = np.asarray(backward_matrix_sparse(log_N, base[0], par.stencil))

    coef = np.zeros((basis.n_coef, grid.n_cells))
    coef[:, 5] = -6.0
    blocked = par.to_log_D(jnp.asarray(coef), time.dt)
    w_blocked = np.asarray(backward_matrix_sparse(log_N, blocked[0], par.stencil))

    st = par.stencil
    nb = next(int(j) for a, j in enumerate(st.idx[5]) if st.mask[5, a] and j != 5)
    slot = next(a for a, j in enumerate(st.idx[nb]) if j == 5)
    assert w_blocked[nb, slot] < 0.05 * w_base[nb, slot]


def test_heavy_tail_keeps_distant_pixels_reachable():
    """The heavy tail keeps distant pixels reachable; a pure exponential underflows."""
    d = jnp.array([0.0, 1.0, 5.0, 20.0, 100.0])
    with_tail = np.asarray(dsp.MixtureKernel(scale=1.0, tail_weight=1e-3).log_kappa(d))
    without = np.asarray(dsp.MixtureKernel(scale=1.0, tail_weight=0.0).log_kappa(d))
    assert without[-1] < -95, "a pure exponential kernel underflows at 100 scale lengths"
    assert with_tail[-1] > -20, "the tail must keep distant pixels reachable"
    assert np.all(np.diff(with_tail) < 0), "kernel must still decay with distance"


def test_kernel_scale_widens_the_kernel(setup):
    grid, time, basis, par = setup
    narrow = np.asarray(par.to_log_D(par.zero_coefficients(), time.dt, log_kernel_scale=jnp.array(-1.0)))
    wide = np.asarray(par.to_log_D(par.zero_coefficients(), time.dt, log_kernel_scale=jnp.array(1.0)))
    st = par.stencil
    far = par.stencil_distance > 0
    # relative to the self-transition, distant neighbours gain weight as scale grows
    rel_narrow = narrow[0][far] - narrow[0][:, 0][:, None].repeat(st.width, 1)[far]
    rel_wide = wide[0][far] - wide[0][:, 0][:, None].repeat(st.width, 1)[far]
    assert rel_wide.mean() > rel_narrow.mean()


def test_gradients_are_finite(setup):
    grid, time, basis, par = setup

    def obj(coef):
        return jnp.sum(jnp.exp(par.to_log_D(coef, time.dt)) ** 2)

    g = jax.grad(obj)(par.zero_coefficients())
    assert g.shape == (basis.n_coef, grid.n_cells)
    assert jnp.all(jnp.isfinite(g)), "masked -690 entries must not produce nan gradients"


def test_parameter_count_follows_the_basis(setup):
    grid, time, basis, par = setup
    assert par.n_params() == basis.n_coef * grid.n_cells
    coarse = dsp.DispersalParameterisation.build(grid, tb.spline(time, n_coef=5))
    assert coarse.n_params() < par.n_params()


# ---------------------------------------------------------------------------
# the field is a rate, not a per-step probability
# ---------------------------------------------------------------------------


def _diag_and_offdiag(par, time, log_scale=-1.0):
    from ancestry_flow.model.transition import backward_matrix_sparse

    log_D = par.to_log_D(
        par.zero_coefficients(), time.dt, log_kernel_scale=jnp.asarray(log_scale),
        log_rate=par.log_rate_for(2e-4, jnp.asarray(log_scale)),
    )
    log_N = jnp.zeros((time.n_steps + 1, par.n_cells))
    M = np.asarray(backward_matrix_sparse(log_N[1], log_D[0], par.stencil))
    self_slot = par.self_slot()
    return float(M[self_slot].mean()), float(M[par.stencil.mask & ~self_slot].mean())


def test_dispersal_is_a_rate_per_generation_not_a_probability_per_step():
    """Refining ``dt`` must not change the physical migration rate.

    The chance of having moved during a step is proportional to ``dt``, and the
    chance of having stayed tends to one as ``dt`` shrinks. Bins are held fixed
    so only the discretisation varies.
    """
    grid = toy.lattice(4)
    bins = np.linspace(0.0, 20_000.0, 6)
    base = np.maximum(1, np.ceil(np.diff(bins) / 500.0)).astype(int)

    rates, diags, dts = [], [], []
    for factor in (1, 2, 4, 8):
        time = build_time_grid(
            bin_edges=np.concatenate([bins[:-1], np.geomspace(bins[-1], 8e6, 5)[:-1], [8e6]]),
            t_spatial=float(bins[-1]), generation_time=1.0,
            steps_per_bin=base * factor, anc_steps_per_bin=4,
        )
        par = dsp.DispersalParameterisation.build(grid, tb.bin_resolution(time))
        diag, off = _diag_and_offdiag(par, time)
        dts.append(float(time.dt[0]))
        diags.append(diag)
        rates.append(off / float(time.dt[0]))  # per-generation migration rate

    # The implied rate converges to the nominal 2e-4 from below: a per-step
    # probability equals rate*dt only in the limit (the softmax denominator
    # exceeds one at finite dt).
    rates = np.array(rates)
    assert rates[-1] == pytest.approx(2e-4, rel=0.05), f"rate settled at {rates[-1]:.3e}"
    assert np.all(np.diff(rates) > 0), "must approach the nominal rate monotonically"
    assert np.all(np.diff(np.diff(rates)) < 0), "and with shrinking increments"

    # If the field were a per-step probability, the implied rate would roughly
    # double with each refinement.
    assert rates[-1] / rates[0] < 1.5, (
        f"implied rate moved by {rates[-1] / rates[0]:.1f}x across an 8x refinement; "
        "the field is behaving as a per-step probability, not a rate"
    )

    # The chance of having moved is ~rate * dt, so 1 - diag must approach
    # halving whenever dt halves.
    gap = 1.0 - np.array(diags)
    ratios = gap[1:] / gap[:-1]
    assert np.all(ratios < 0.6), f"gap ratios {ratios} should approach 0.5"
    assert ratios[-1] == pytest.approx(0.5, abs=0.05)
    assert diags[-1] > 0.96, f"diagonal only reached {diags[-1]:.4f} at dt={dts[-1]:.1f}"


def test_self_slot_excludes_padding():
    """Padded stencil slots carry index 0, so cell 0's padding compares equal to
    cell 0 and would be counted as a self-transition without the mask.
    """
    grid = toy.lattice(4)
    time = build_time_grid(
        bin_edges=geometric_bin_edges(5_000.0, 5, 1e6, 3),
        t_spatial=5_000.0, generation_time=1.0,
        dt_max=5_000.0 / 10,
        anc_steps_per_bin=max(1, round(10 / 3)),
    )
    par = dsp.DispersalParameterisation.build(grid, tb.bin_resolution(time))
    ss = par.self_slot()

    assert ss.sum() == grid.n_cells, "exactly one self slot per destination"
    assert not np.any(ss & ~par.stencil.mask), "a padded slot is never the self slot"
    rows, slots = np.where(ss)
    np.testing.assert_array_equal(par.stencil.idx[rows, slots], rows)


# ---------------------------------------------------------------------------
# conductance from covariates
# ---------------------------------------------------------------------------


def _cov_setup(link, offset=None, width=1.5):
    from ancestry_flow.bench import scenarios
    from ancestry_flow.fit.pipeline import FitSpec, initial_theta, make_objective
    from ancestry_flow.grid import covariates as cov
    from ancestry_flow.params.dispersal import ConductanceCovariates

    edges = np.array([0.0, 250.0, 750.0, 1750.0, 3750.0, 7750.0, 12000.0, 20000.0])
    s = scenarios.expansion_front(kernel_dispersal=True, colonization_model=True,
                                  spatial_bin_edges=edges, dt_max=125.0,
                                  migration=6.25e-5, kernel_log_scale=-1.0)
    pa, pb = scenarios.all_pairs(s.cells)
    basis = tb.bin_resolution(s.time)
    v = cov.smooth_field(s.grid, width=width)
    cc = ConductanceCovariates(values=cov.stack_pixels(s.grid, v), link=link, offset=offset)
    spec = FitSpec(scenario=s, basis=basis, pairs=(pa, pb), colonization=s.colonization,
                   fit_dispersal=True, use_sparse=False,
                   kernel_scale=-1.0, conductance_covariates=cc,
                   dispersal=dsp.DispersalParameterisation.build(s.grid, basis))
    obs = jnp.asarray(s.truth_pairs(pa, pb))
    obj = make_objective(spec, obs)
    return spec, obj, initial_theta(spec, jax.random.PRNGKey(0)), s


def test_covariate_conductance_replaces_the_free_field():
    """One coefficient per covariate instead of n_coef x K free numbers."""
    spec, _, theta, s = _cov_setup("log")
    assert "cov_beta" in theta and "c" not in theta
    assert theta["cov_beta"].shape == (1,)
    free = spec.basis.n_coef * s.grid.n_cells
    assert theta["cov_beta"].size < free / 100, f"{free} free numbers replaced by 1"


def test_covariate_coefficient_actually_moves_the_criterion():
    """The covariate is actually applied: the criterion varies with beta and the
    gradient is non-zero and matches a central difference."""
    _, obj, theta, _ = _cov_setup("log")
    f = lambda b: float(obj({**theta, "cov_beta": jnp.asarray([b])}).total)
    vals = [f(b) for b in (-1.0, -0.5, 0.0, 0.5, 1.0)]
    assert max(vals) - min(vals) > 1.0, f"criterion barely moves with beta: {vals}"

    g = float(np.asarray(jax.grad(lambda t: obj(t).total)(
        {**theta, "cov_beta": jnp.asarray([0.0])})["cov_beta"])[0])
    fd = (f(1e-5) - f(-1e-5)) / 2e-5
    assert g == pytest.approx(fd, rel=1e-4), f"analytic {g} vs finite difference {fd}"
    assert abs(g) > 1e-3


def test_linear_link_without_an_intercept_is_rejected():
    """beta is exactly unidentifiable there: the pair term is
    log(beta) + log(0.5*(v_i+v_j)), and the constant log(beta) cancels in the
    backward matrix's softmax."""
    from ancestry_flow.params.dispersal import ConductanceCovariates

    with pytest.raises(ValueError, match="linear link needs an offset"):
        ConductanceCovariates(values=np.ones((1, 9)), link="linear")


def test_linear_link_with_an_intercept_is_identifiable():
    _, obj, theta, s = _cov_setup("linear", offset=np.ones(25))
    f = lambda b: float(obj({**theta, "cov_beta": jnp.asarray([b])}).total)
    vals = [f(b) for b in (0.5, 1.0, 2.0, 4.0)]
    assert max(vals) - min(vals) > 1.0, f"criterion flat in beta: {vals}"


def test_pixel_average_bridges_pixel_and_edge_covariates():
    """One measured per-pixel field can drive both processes: migration consumes
    per-pixel covariates, colonisation consumes edge ones."""
    from ancestry_flow.grid import covariates as cov
    from ancestry_flow.regularize.penalties import edge_list

    grid = toy.lattice(4)
    v = cov.smooth_field(grid)
    e = cov.pixel_average(grid, v)
    edges = edge_list(grid)
    assert e.shape == (len(edges),)
    np.testing.assert_allclose(e, 0.5 * (v[edges[:, 0]] + v[edges[:, 1]]))
    with pytest.raises(ValueError, match="pixels"):
        cov.pixel_average(grid, np.ones(3))
