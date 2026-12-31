"""Tests for the collision-kernel option, eta/s(T), aHydro and the physics-initialised KLTC."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lnnqgp.data import make_bjorken, make_gubser
from lnnqgp.flows import bjorken, gubser
from lnnqgp.kinetic import Hierarchy, eta_s_T, kernel_rates, rs_moment_table
from lnnqgp.models import ETA_FUNCS, RS_TABLE, build, simulate

KEYS = ("chi", "lneps", "a", "ath", "asg")
J = lambda d: {k: jnp.asarray(d[k], dtype=jnp.float32) for k in KEYS}


def test_kernel_rates():
    assert np.allclose(kernel_rates([0, 2, 4, 6], "rta"), [0, 1, 1, 1])
    assert np.allclose(kernel_rates([0, 2, 4, 6], "diff"), [0, 1, 20 / 6, 7])


def test_diffusion_kernel_conserves_energy_and_isotropises_faster():
    flow = gubser(-2, 2)
    s = np.linspace(-2, 2, 81)
    a = Hierarchy(32, "rta").solve(flow, 0.2, 1.0, 10.0, s)
    b = Hierarchy(32, "diff").solve(flow, 0.2, 1.0, 10.0, s)
    # same shear relaxation -> same NS limit; faster non-hydro decay -> smaller l=4 moment
    assert np.mean(np.abs(b["g"][2])) < np.mean(np.abs(a["g"][2]))
    for sol in (a, b):
        A, ath, asg = flow.rates_s(s)
        lhs = np.gradient(sol["lneps"], s)
        rhs = -(4 / 3) * ath - 2 * asg * sol["chi"]
        assert np.max(np.abs(lhs - rhs)[2:-2]) < 5e-3


def test_eta_functions_agree():
    T = np.linspace(0.2, 4, 50)
    assert np.allclose(eta_s_T(T), np.asarray(ETA_FUNCS["T"](jnp.asarray(T))), atol=1e-6)


def test_rs_table_consistent_with_hierarchy():
    H = Hierarchy(16)
    for xi in [-0.5, 0.0, 2.0, 30.0]:
        g = H.rs_initial(xi)
        h4 = np.interp(g[1] / 10, RS_TABLE[:, 0], RS_TABLE[:, 1])
        assert h4 == pytest.approx(g[2] / 10, abs=2e-4)


@pytest.fixture(scope="module")
def gb():
    return make_gubser(5, np.random.default_rng(3), Hierarchy(32))


def test_untrained_kltc_phys_n1_is_ahydro(gb):
    m, a = build("KLTC-phys", 1), build("aHydro")
    p = m.init(jax.random.PRNGKey(0))
    c1, l1 = simulate(m, p, J(gb))
    c2, l2 = simulate(a, {}, J(gb))
    assert np.max(np.abs(np.asarray(c1 - c2))) < 1e-6


def test_ahydro_beats_dnmr_on_rta(gb):
    e = lambda name: float(np.sqrt(np.mean((np.asarray(simulate(build(name), {}, J(gb))[0]) - gb["chi"]) ** 2)))
    assert e("aHydro") < e("DNMR")


def test_rs_hierarchy_converges_with_n(gb):
    errs = []
    for n in (1, 2, 3, 5):
        m = build("KLTC-phys", n)
        c, _ = simulate(m, m.init(jax.random.PRNGKey(0)), J(gb))
        errs.append(float(np.sqrt(np.mean((np.asarray(c) - gb["chi"]) ** 2))))
    assert errs[-1] < errs[0] and errs[-1] < 2e-4


def test_simulate_with_eta_T():
    d = make_bjorken(3, np.random.default_rng(0), Hierarchy(32), eta=eta_s_T)
    m = build("KLTC-phys", 3)
    c, _ = simulate(m, m.init(jax.random.PRNGKey(0)), J(d), "T")
    assert np.max(np.abs(np.asarray(c) - d["chi"])) < 0.02
