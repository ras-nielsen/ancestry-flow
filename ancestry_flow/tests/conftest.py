import pytest

from ancestry_flow.config.device import Precision, configure

# float64 everywhere in the test suite. Tolerances assume float64; a test that
# fails only in float32 indicates a precision issue, not a reason to loosen it.
configure(Precision.development())


@pytest.fixture(scope="session")
def x64_enabled():
    import jax.numpy as jnp

    assert jnp.zeros(1).dtype == jnp.float64, "x64 did not take effect"
    return True
