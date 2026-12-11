"""Monotone occupancy: one arrival time per deme.

A free occupancy field can switch a deme between occupied and empty many times;
this parameterisation allows at most one transition per deme.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ancestry_flow.bench import scenarios
from ancestry_flow.params.colonization import LOG_PI_FLOOR
from ancestry_flow.params.occupancy import MonotoneOccupancy


@pytest.fixture
def scen():
    return scenarios.expansion_front()


def test_reproduces_the_true_occupancy_field(scen):
    """The true occupancy of a single expansion is exactly representable."""
    mono = MonotoneOccupancy(scen.time)
    v = jnp.asarray(mono.from_arrival(scen.arrival))
    np.testing.assert_allclose(
        np.asarray(mono.log_pi(v)), np.asarray(scen.log_pi), atol=1e-12
    )


def test_occupancy_is_monotone_in_time(scen):
    """At most one transition per deme, for *any* parameter value."""
    mono = MonotoneOccupancy(scen.time)
    rng = np.random.default_rng(0)
    for _ in range(20):
        v = jnp.asarray(rng.uniform(-0.5, 1.5, scen.grid.n_cells))
        pi = np.exp(np.asarray(mono.log_pi(v)))[: scen.time.n_steps]
        assert np.all(np.diff(pi, axis=0) <= 1e-12), "occupancy must not increase into the past"
        assert mono.switches(v) <= scen.grid.n_cells


def test_switch_count_matches_the_truth(scen):
    mono = MonotoneOccupancy(scen.time)
    v = jnp.asarray(mono.from_arrival(scen.arrival))
    assert mono.switches(v) == 24, "one transition per deme except the always-occupied origin"


def test_parameter_count_collapses(scen):
    """One parameter per deme instead of one per deme and time step."""
    mono = MonotoneOccupancy(scen.time)
    free = (scen.time.n_steps + 1) * scen.grid.n_cells
    assert mono.n_params(scen.grid.n_cells) == scen.grid.n_cells
    assert mono.n_params(scen.grid.n_cells) < free / 50


def test_arrival_round_trips(scen):
    mono = MonotoneOccupancy(scen.time)
    a = np.array([1000.0, 8000.0, 19000.0, 25000.0, 500.0] * 5)
    np.testing.assert_allclose(
        np.asarray(mono.arrival(jnp.asarray(mono.from_arrival(a)))), a, rtol=1e-12
    )


def test_occupancy_reaches_genuine_emptiness(scen):
    """A deme before its arrival must be empty to numerical precision, not merely
    sparse -- otherwise lineages leak into unsettled territory."""
    mono = MonotoneOccupancy(scen.time)
    v = jnp.asarray(mono.from_arrival(np.full(scen.grid.n_cells, 2000.0)))
    pi = np.exp(np.asarray(mono.log_pi(v)))
    deep = pi[scen.time.n_steps - 1]
    assert deep.max() < 1e-20, f"deepest occupancy only {deep.max():.1e}"
    assert np.isfinite(np.asarray(mono.log_pi(v))).all()


def test_gradient_is_nonzero_for_an_empty_deme(scen):
    """The derivative with respect to arrival time is non-zero even for an empty
    deme, since moving the arrival time always moves the transition."""
    mono = MonotoneOccupancy(scen.time)

    def total_occupancy(v):
        return jnp.sum(jnp.exp(mono.log_pi(v)))

    v = jnp.asarray(mono.from_arrival(np.full(scen.grid.n_cells, 1000.0)))
    g = jax.grad(total_occupancy)(v)
    assert jnp.all(jnp.isfinite(g))
    assert float(jnp.min(jnp.abs(g))) > 1e-6, "arrival times must remain steerable"


def test_transition_occupies_exactly_one_step(scen):
    """Occupancy is an indicator averaged over a step, so it is 0 or 1 everywhere
    except the single step containing the arrival (no smoothing band: a soft
    transition would leave mass in demes that do not yet exist).
    """
    mono = MonotoneOccupancy(scen.time)
    edges = np.asarray(scen.time.edges)
    # exactly on a step edge, so nothing should be partial at all
    on_edge = float(edges[len(edges) // 2])
    v = jnp.asarray(mono.from_arrival(np.full(scen.grid.n_cells, on_edge)))
    log_pi = np.asarray(mono.log_pi(v))

    # "Empty" is the floor, not literal zero: exp(-700) underflows to zero in
    # float32, so log is never handed a zero and pi never reaches it exactly.
    empty = log_pi <= LOG_PI_FLOOR
    full = log_pi == 0.0
    partial = ~(empty | full)

    assert partial.sum(axis=0).max() <= 1, (
        f"a deme is partially occupied in {partial.sum(axis=0).max()} steps; "
        "the arrival falls in at most one"
    )
    assert np.exp(log_pi[empty]).max() < 1e-20, "un-colonised must be empty, not sparse"

    # Half-way through a step: exactly one partial cell per deme, at 0.5.
    # Taken from the grid since dt varies with the bins.
    i = len(edges) // 2
    midpoint = 0.5 * (edges[i] + edges[i + 1])
    off = jnp.asarray(mono.from_arrival(np.full(scen.grid.n_cells, midpoint)))
    lp = np.asarray(mono.log_pi(off))
    part = ~((lp <= LOG_PI_FLOOR) | (lp == 0.0))
    assert (part.sum(axis=0) == 1).all()
    np.testing.assert_allclose(np.exp(lp[part]), 0.5, atol=1e-12)
