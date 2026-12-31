"""Model / integrator tests (JAX)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from lnnqgp.data import make_bjorken, make_gubser
from lnnqgp.kinetic import Hierarchy
from lnnqgp.models import build, kltc, simulate

KEYS = ("chi", "lneps", "a", "ath", "asg")


@pytest.fixture(scope="module")
def batches():
    rng = np.random.default_rng(0)
    H = Hierarchy(32)
    bj = make_bjorken(6, rng, H)
    gb = make_gubser(6, rng, H)
    return {"bj": bj, "gb": gb}


def J(d):
    return {k: jnp.asarray(d[k], dtype=jnp.float64) for k in KEYS}


@pytest.fixture(autouse=True, scope="module")
def x64():
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", False)


def test_kltc_with_dnmr_weights_is_dnmr(batches):
    """A one-neuron linear kinetic LTC with c=-2/5, W=-5/7, kappa=1 *is* DNMR hydro."""
    m = kltc(1, nonlinear=False)
    p = m.init(jax.random.PRNGKey(0))
    p = dict(p, c=jnp.array([-0.4]), W=jnp.array([[-5 / 7]]), log_kappa=jnp.zeros(1))
    d = build("DNMR")
    for key in ("bj", "gb"):
        b = J(batches[key])
        c1, l1 = simulate(m, p, b)
        c2, l2 = simulate(d, {}, b)
        assert np.max(np.abs(np.asarray(c1 - c2))) < 1e-12
        assert np.max(np.abs(np.asarray(l1 - l2))) < 1e-12


@pytest.mark.parametrize("key", ["bj", "gb"])
def test_exact_kinetic_theory_is_a_linear_kltc(batches, key):
    """RTA kinetic theory = KLTC-lin with c = M[1:,0]/10, W = M[1:,1:], kappa = 1.
    Integrated with the *same* RK4 integrator the ML models use, it reproduces
    the ground truth."""
    n = 16
    H = Hierarchy(n + 1)
    m = kltc(n, nonlinear=False)
    p = dict(m.init(jax.random.PRNGKey(0)), c=jnp.asarray(H.M[1:, 0] / 10),
             W=jnp.asarray(H.M[1:, 1:]), log_kappa=jnp.zeros(n))
    xi = batches[key]["xi0"]
    h0 = jnp.asarray(np.stack([H.rs_initial(x)[1:] / 10 for x in xi]))
    m.init_state = lambda params, chi0: h0
    b = J(batches[key])
    chi, le = simulate(m, p, b)
    assert np.max(np.abs(np.asarray(chi) - batches[key]["chi"])) < 2e-3
    assert np.max(np.abs(np.asarray(le) - batches[key]["lneps"])) < 2e-3


def test_rk4_dnmr_matches_scipy(batches):
    b = batches["gb"]
    i = 0
    d = build("DNMR")
    chi, le = simulate(d, {}, J({k: b[k][i:i + 1] for k in KEYS}))
    s = b["s"]

    def rhs(t, y):
        th, sg = 2 * np.tanh(t), -(2 / 3) * np.tanh(t)
        T = np.exp(y[0] / 4)
        tR = 1.0 / T
        return [-(4 / 3) * th - 2 * sg * y[1], -y[1] / tR + sg * (-0.4 - 5 / 7 * y[1] + 2 * y[1] ** 2)]

    sol = solve_ivp(rhs, (s[0], s[-1]), [b["lneps"][i, 0], b["chi"][i, 0]], t_eval=s, rtol=1e-10, atol=1e-12)
    assert np.max(np.abs(np.asarray(chi[0]) - sol.y[1])) < 1e-5
    assert np.max(np.abs(np.asarray(le[0]) - sol.y[0])) < 1e-5


@pytest.mark.parametrize("name", ["KLTC", "KLTC-lin", "LTC", "LTC-K", "NODE", "NODE-K", "GRU"])
def test_models_run_and_conserve_energy(batches, name):
    """Any closure: ln eps obeys d ln eps/ds = -(4/3) a theta - 2 a sigma chi (to RK4 accuracy)."""
    m = build(name)
    p = m.init(jax.random.PRNGKey(1))
    b = J(batches["gb"])
    chi, le = simulate(m, p, b)
    chi, le = np.asarray(chi), np.asarray(le)
    assert np.all(np.isfinite(chi)) and np.all(np.isfinite(le))
    assert np.allclose(chi[:, 0], batches["gb"]["chi"][:, 0])
    ath, asg = batches["gb"]["ath"][:, ::2], batches["gb"]["asg"][:, ::2]
    dle = np.gradient(le, batches["gb"]["s"], axis=1)
    pred = -(4 / 3) * ath - 2 * asg * chi
    tol = 0.05 if name == "GRU" else 5e-3   # GRU uses a midpoint rule
    assert np.max(np.abs(dle - pred)[:, 2:-2]) < tol


def test_kltc_linear_in_sigma():
    """KLTC vector field is exactly affine in sigma (the time-reparametrisation prior)."""
    m = build("KLTC", 3)
    p = m.init(jax.random.PRNGKey(2))
    p["N"] = [(w + 0.3, bb + 0.1) for w, bb in p["N"]]
    h = jax.random.normal(jax.random.PRNGKey(3), (5, 3)) * 0.1
    tR = jnp.ones(5) * 0.7
    th = jnp.zeros(5)
    f = lambda s: m.dh(p, h, jnp.ones(5) * s, th, tR)
    assert np.allclose(np.asarray(f(2.0) - 2 * f(1.0) + f(0.0)), 0, atol=1e-10)
    assert np.allclose(np.asarray(f(-1.0) - (2 * f(0.0) - f(1.0))), 0, atol=1e-10)
