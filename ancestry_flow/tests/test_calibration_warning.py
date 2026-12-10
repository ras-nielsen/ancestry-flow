"""bin_calibration is off by default and warns when combined with sizes that
change over time (the shared per-bin weights nearly mimic a common size change)."""

import warnings

import numpy as np
import pytest

from ancestry_flow.bench import scenarios
from ancestry_flow.fit.pipeline import FitSpec
from ancestry_flow.params.time_basis import TimeBasis, bin_resolution


def _spec(**kw):
    scen = scenarios.migration_grid(side=3)
    pa, pb = scenarios.all_pairs(scen.cells)
    kw.setdefault("basis", bin_resolution(scen.time))
    return FitSpec(scenario=scen, pairs=(pa, pb),
                   edge_migration=scen.edge_migration, **kw)


def test_calibration_is_off_by_default():
    assert _spec().bin_calibration is False


def test_warns_with_time_varying_sizes():
    with pytest.warns(UserWarning, match="close to unidentifiable"):
        _spec(fit_size=True, bin_calibration=True)


def test_silent_with_constant_sizes_or_calibration_off():
    scen = scenarios.migration_grid(side=3)
    const = TimeBasis(np.ones((scen.time.n_steps + 1, 1)), "constant")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _spec(fit_size=True, bin_calibration=True, basis=const)
        _spec(fit_size=True, bin_calibration=False)
