"""Tests for the referee-driven additions: no-MLP KLTC, non-RS initial states,
the coupled (non-diagonal, nonlinear) kernel and the collision-network KLTC."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lnnqgp.data import make_gubser
from lnnqgp.flows import bjorken, gubser
from lnnqgp.kinetic import Hierarchy, collision_matrix, rs_F, sample_nonrs
from lnnqgp.models import RS_TABLE, build, n_params, simulate

KEYS = ("chi", "lneps", "a", "ath", "asg", "g0")
J = lambda d: {k: jnp.asarray(d[k], dtype=jnp.float32) for k in KEYS}


@pytest.mark.parametrize("n,expected", [(1, 3), (2, 8), (3, 15)])
def test_no_mlp_kltc_parameter_count(n, expected):
    m = build("KLTC-phys-lin", n)
    assert n_params(m.init(jax.random.PRNGKey(0))) == expected       # kappa, c, W


def test_coupled_kernel_is_positive_definite_and_conserving():
    ells = 2 * np.arange(16)
    R, gamma = collision_matrix(ells, "coupled")
    assert np.all(R[0] == 0) and np.all(R[:, 0] == 0)                 # energy conserved
    assert np.linalg.eigvalsh(R[1:, 1:]).min() > 0.99                 # strictly dissipative
    assert not np.allclose(R, np.diag(np.diag(R)))                    # genuinely non-diagonal
    assert gamma > 0


def test_coupled_kernel_matches_physical_viscosity():
    """tau_scale makes the late-time Navier-Stokes limit use the *physical* eta/s."""
    flow = bjorken(1.0, 2000.0)
    s = np.linspace(flow.s0, flow.s1, 300)
    sol = Hierarchy(32, "coupled").solve(flow, 0.2, 3.0, 0.0, s)
    w = np.exp(s[-1]) * np.exp(sol["lneps"][-1] / 4) / (5 * 0.2)
    assert sol["chi"][-1] == pytest.approx(-(4 / 15) / w, rel=0.05)


def test_coupled_kernel_conserves_energy_momentum():
    flow = gubser(-2, 2)
    s = np.linspace(-2, 2, 81)
    sol = Hierarchy(32, "coupled").solve(flow, 0.2, 1.0, 10.0, s)
    a, ath, asg = flow.rates_s(s)
    lhs = np.gradient(sol["lneps"], s)
    assert np.max(np.abs(lhs - (-(4 / 3) * ath - 2 * asg * sol["chi"]))[2:-2]) < 5e-3


def test_nonrs_states_are_normalised_and_outside_rs_family():
    rng = np.random.default_rng(0)
    H = Hierarchy(32)
    off = []
    for _ in range(20):
        F, _ = sample_nonrs(rng)
        g = H.project(F)
        assert g[0] == pytest.approx(1.0)
        off.append(abs(g[2] / 10 - np.interp(g[1] / 10, RS_TABLE[:, 0], RS_TABLE[:, 1])))
    assert np.median(off) > 0.02                                      # g_4 differs from RS at equal chi


def test_rs_F_has_unit_energy():
    u = np.linspace(-1, 1, 200001)
    for xi in (-0.5, 0.0, 10.0):
        assert np.trapezoid(rs_F(xi)(u), u) / 2 == pytest.approx(1.0, abs=1e-6)


@pytest.fixture(scope="module")
def gb_nonrs():
    return make_gubser(5, np.random.default_rng(5), Hierarchy(32), ic="nonrs")


def test_models_use_true_initial_moments(gb_nonrs):
    m = build("KLTC-phys", 3)
    p = m.init(jax.random.PRNGKey(0))
    h0 = m.init_state(p, jnp.asarray(gb_nonrs["g0"]))
    assert np.allclose(np.asarray(h0), gb_nonrs["g0"][:, :3], atol=1e-6)


def test_kltc_collision_net_initialises_to_rs_hierarchy(gb_nonrs):
    b = J(gb_nonrs)
    for n in (2, 3):
        a, c = build("KLTC-C", n), build("KLTC-phys", n)
        x, _ = simulate(a, a.init(jax.random.PRNGKey(0)), b)
        y, _ = simulate(c, c.init(jax.random.PRNGKey(0)), b)
        assert np.max(np.abs(np.asarray(x - y))) < 1e-7


def test_collision_net_vanishes_at_equilibrium():
    m = build("KLTC-C", 3)
    p = m.init(jax.random.PRNGKey(1))
    p["Nc"] = [(W + 0.2, b + 0.1) for W, b in p["Nc"]]               # make N_c non-trivial
    out = m.dh(p, jnp.zeros((4, 3)), jnp.zeros(4), jnp.zeros(4), jnp.ones(4))
    assert np.allclose(np.asarray(out), 0, atol=1e-7)                 # equilibrium is a fixed point
