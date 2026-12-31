"""Linear response, symmetric collision networks, learned-closure baseline and static data."""
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from lnnqgp.models import build  # noqa: E402


def static_batch(n=400, ds=0.04, g0=(-0.04, 0.0, 0.0, 0.0, 0.0, 0.0)):
    z = jnp.zeros((1, 2 * n + 1))
    return {"chi": jnp.full((1, n + 1), g0[0]), "lneps": jnp.zeros((1, n + 1)), "a": jnp.ones((1, 2 * n + 1)),
            "ath": z, "asg": z, "g0": jnp.asarray([g0])}


@pytest.mark.parametrize("n", [3, 5])
def test_sym_collision_matrix_is_symmetric_psd(n):
    m = build("KLTC-C-sym", n)
    p = m.init(jax.random.PRNGKey(0))
    p["L"] = jax.random.normal(jax.random.PRNGKey(1), (n, n))
    K = np.asarray(m.kmat(p))
    assert np.allclose(K, K.T)
    assert np.linalg.eigvalsh(K).min() > -1e-10
    assert np.allclose(np.asarray(m.kmat(m.init(jax.random.PRNGKey(0)))), np.eye(n))   # init = RSH


def test_sym_network_static_kernel_is_completely_monotone():
    """With K = L L^T and the impulse on the readout neuron, chi(t) = chi0 * sum_i w_i exp(-l_i t), w_i >= 0:
    no sign change and |chi| non-increasing, for any learned L and any kinematic parameters."""
    from lnnqgp.models import simulate
    m = build("KLTC-C-sym", 4)
    for seed in range(5):
        p = m.init(jax.random.PRNGKey(seed))
        p["L"] = 1.5 * jax.random.normal(jax.random.PRNGKey(10 + seed), (4, 4))
        p["W"] = p["W"] + jax.random.normal(jax.random.PRNGKey(20 + seed), p["W"].shape)   # irrelevant at sigma=0
        chi, _ = simulate(m, p, static_batch(), 0.198)
        chi = np.asarray(chi[0])
        assert np.all(chi <= 1e-9) and np.all(np.diff(np.abs(chi)) <= 1e-9)


def test_unconstrained_collision_matrix_can_overshoot():
    from lnnqgp.models import simulate
    m = build("KLTC-C-lin", 2)
    p = m.init(jax.random.PRNGKey(0))
    p["K"] = jnp.asarray([[1.0, 2.0], [-0.6, 0.1]])          # stable (eigenvalues have positive real part)
    chi, _ = simulate(m, p, static_batch(), 0.198)
    assert np.asarray(chi).max() > 1e-4                         # G changes sign: not a physical kernel


def test_mlc_builds_and_runs():
    from lnnqgp.models import simulate
    for n in (2, 3):
        m = build("MLC", n)
        p = m.init(jax.random.PRNGKey(0))
        chi, le = simulate(m, p, static_batch(), 0.198)
        assert np.all(np.isfinite(np.asarray(chi))) and np.all(np.isfinite(np.asarray(le)))


@pytest.fixture(scope="module")
def nr():
    import network_response
    return network_response


@pytest.mark.parametrize("name", ["aHydro", "DNMR"])
def test_single_mode_models_give_rta_ratio(nr, name):
    """Any one-mode exponential relaxation gives tau_pi T/(eta/s) = -2/G(0) = 5, whatever its rate."""
    m = build(name)
    r = nr.run(m, {}, 0.198)
    assert r["ratio"] == pytest.approx(5.0, rel=2e-3)


def test_exact_linear_response_reproduces_leading_log_value():
    import linear_response as lr
    t, G2, T = lr.response(2, nq=32, nu=12, qmax=30.0, t1=40.0, nt=801)
    I0, tau_pi = lr.moments(t, G2)
    eta_s = -(T / 2) * I0
    assert G2[0] == pytest.approx(-0.4, rel=2e-3)              # static susceptibility (free-streaming source)
    assert np.all(G2 <= 1e-7) and np.all(np.diff(np.abs(G2)) <= 1e-7)    # up to solver tolerance
    assert tau_pi * T / eta_s == pytest.approx(6.32, rel=0.02)  # Hong & Teaney, leading-log pure glue
    assert eta_s == pytest.approx(0.199, rel=0.03)


def test_static_initial_states_are_at_unit_temperature():
    import make_static as ms
    L = ms.solver()
    fbe = 1.0 / np.expm1(L.q)[:, None] * np.ones(L.nu)[None, :]
    e0, *_ = L.moments(fbe, 1.0)
    for kind, amp in (("stretch", 0.5), ("stretch", -0.4), ("rs", 10.0)):
        f, lnS0 = ms.initial(kind, amp)
        e, *_ = L.moments(f, np.exp(lnS0))
        assert e == pytest.approx(e0, rel=1e-6)


def test_third_order_hydro_is_jaiswal_for_bjorken():
    """In Bjorken flow (sigma = 2/(3 tau)), with phi = pi/(e+P) = -chi, TOH must read
    d phi/d tau = -phi/tau_pi + 4/(15 tau) - (lambda - 4/3) phi/tau - (5 chi_J + 4/3) phi^2/tau,
    lambda = 38/21, chi_J = 72/245 (Jaiswal 2013)."""
    m = build("TOH")
    tau, tauR = 1.7, 0.6
    for phi in (-0.1, 0.05, 0.2):
        h = jnp.asarray([[-phi]])
        dchi = float(m.dh({}, h, jnp.asarray([2 / (3 * tau)]), jnp.asarray([1 / tau]), jnp.asarray([tauR]))[0, 0])
        lam, chiJ = 38 / 21, 72 / 245
        dphi = -phi / tauR + 4 / (15 * tau) - (lam - 4 / 3) * phi / tau - (5 * chiJ + 4 / 3) * phi**2 / tau
        assert -dchi == pytest.approx(dphi, rel=1e-6)


def test_exact_kinematics_variants_and_ns_penalty():
    import train
    from lnnqgp.models import n_params
    for name, npar in (("KLTC-C-sym", 21), ("KLTC-C-sym-fixc", 18), ("KLTC-C-sym-fixcW", 9)):
        m = build(name, 3)
        p = m.init(jax.random.PRNGKey(0))
        assert sum(np.size(v) for v in jax.tree_util.tree_leaves(p)) == npar          # stored (full L)
        assert n_params(p) == npar - 3                                               # independent: L triangular
        assert float(train.ns_penalty(m, p)) == pytest.approx(0.0, abs=1e-12)   # init: exact NS tail
    m = build("KLTC-C-sym", 3)
    p = m.init(jax.random.PRNGKey(0)); p["L"] = 0.8 * jnp.eye(3)
    assert float(train.ns_penalty(m, p)) > 0.1


def test_reverse_datasets_train_on_gubser_and_share_test_sets():
    import os
    if not os.path.exists("results/dataset_rev.npz"):
        pytest.skip("reverse datasets not built")
    for rev, fwd in (("dataset_rev", "dataset"), ("dataset_coupled_rev", "dataset_coupled"), ("dataset_llqcd_rev", "dataset_llqcd")):
        r, f = np.load(f"results/{rev}.npz"), np.load(f"results/{fwd}.npz")
        assert r["train/s"][0] < 0 < r["train/s"][-1]                       # Gubser time rho in [-2, 2]
        assert np.any(r["train/asg"] > 0) and np.any(r["train/asg"] < 0)   # shear changes sign in training
        for t in ("test_bjorken", "test_gubser", "test_synthetic"):
            assert np.array_equal(r[f"{t}/chi"], f[f"{t}/chi"])


def test_be_gram_source_identity():
    """Exact free-streaming shear source c_2^(k) = -(k+1)/10 satisfies c_2 = -(1/alpha_{k=3}) G e_{k=3}."""
    from lnnqgp.multiweight import be_gram, be_gram_chem, kin_matrix
    for ws in [(3, 4, 5), (2, 3, 4, 5)]:
        G, Gh, Gih, alpha = be_gram(ws)
        assert np.allclose(G, G.T, atol=1e-14)
        assert np.linalg.eigvalsh(G).min() > 0
        assert np.allclose(Gh @ Gh, G, atol=1e-12)
        assert np.allclose(Gh @ Gih, np.eye(len(ws)), atol=1e-12)
        j3 = ws.index(3)
        c_ex = np.array([kin_matrix(k, 2)[1, 0] / 10.0 for k in ws])
        assert np.allclose(-G[:, j3] / alpha[j3], c_ex, rtol=1e-12)
        G0, G0h, G0ih = be_gram_chem(ws)
        assert np.linalg.eigvalsh(G0).min() > 0
        assert np.allclose(G0h @ G0ih, np.eye(len(ws) - 1), atol=1e-12)


@pytest.mark.parametrize("name", ["KLTC-MWGPK:w2345:a3", "KLTC-MWGPCK:w2345:a3", "KLTC-MWGPMK:w2345:a3", "KLTC-MWGPM:w2345:a3"])
def test_gram_mw_complete_monotonicity_and_so3_isotropy(name):
    """Gram-metric multi-weight networks guarantee:
    (i) exact SO(3) isotropy: non-equilibrium chemistry r_k != 0 with g_l = 0 produces dg_l/dt = 0;
    (ii) exact complete monotonicity of the multi-weight shear-impulse kernel G(t) = e_0^T exp(-K t/tau_R) c
         for ANY learned L_l (all spectral weights >= 0, no sign change);
    (iii) nonzero gradient on chemistry block L0 when chemistry gating is active."""
    from scipy.linalg import expm
    from lnnqgp.models import n_params
    m = build(name)
    p = m.init(jax.random.PRNGKey(0))
    # Randomise L_l and chemistry gates
    rng = jax.random.PRNGKey(7)
    for k in list(p.keys()):
        rng, sk = jax.random.split(rng)
        if k.startswith("L"):
            p[k] = p[k] + 0.4 * jax.random.normal(sk, p[k].shape)
        elif k.startswith(("vg", "Vg")):
            p[k] = 0.5 * jax.random.normal(sk, p[k].shape)
    # (i) SO(3) isotropy: r_k != 0, all angular moments = 0, sigma = 0 -> angular dh/dt == 0
    h_iso = np.zeros((3, m.n))
    for st in (3, 7, 11):   # r_2, r_4, r_5 indices for w2345:a3
        h_iso[:, st] = np.array([-0.5, 0.3, 1.2])
    dh_iso = np.asarray(m.dh(p, jnp.asarray(h_iso), jnp.zeros(3), jnp.zeros(3), jnp.ones(3)))
    ang_idx = [i for i in range(m.n) if i not in (3, 7, 11)]
    assert np.allclose(dh_iso[:, ang_idx], 0.0, atol=1e-12)
    # (ii) Complete monotonicity of true Eq. (12) shear-impulse response G(t) = e_0^T exp(-K t/tau_R) c
    K = np.asarray(m.kmat(p), dtype=np.float64)
    c = np.asarray(m.source(p), dtype=np.float64)
    e0 = np.zeros(m.n); e0[0] = 1.0
    ts = np.linspace(0.0, 20.0, 201)
    G = np.array([e0 @ expm(-K * ti) @ c for ti in ts])
    assert G[0] == pytest.approx(-0.4, abs=1e-6)
    assert np.all(G <= 1e-6) and np.all(np.diff(np.abs(G)) <= 1e-6)
    # Exact spectral-weight positivity in the Gram-orthonormal l=2 block
    from lnnqgp.multiweight import be_gram
    _, Gh, Gih, _ = be_gram(m.weights)
    ix2 = [3 + 1, 0, 7 + 1, 11 + 1]   # l=2 indices ordered as weights=(2,3,4,5): k=2(4), k=3(0), k=4(8), k=5(12)
    K2_sym = Gih @ K[np.ix_(ix2, ix2)] @ Gh
    assert np.allclose(K2_sym, K2_sym.T, atol=1e-5)
    evals, evecs = np.linalg.eigh(0.5 * (K2_sym + K2_sym.T))
    assert evals.min() >= -1e-5
    v_read = Gh[1, :]                  # G^{1/2} e_{k=3}
    c2_tilde = Gih @ (-c[ix2])
    w_spec = (evecs.T @ v_read) * (evecs.T @ c2_tilde)
    assert w_spec.min() >= -1e-5
    # (iii) Nonzero gradient through chemistry block L0 when chem_gate != none
    sub = name.split(":")[0].split("-")[1][2:]
    if "C" in sub or "M" in sub:
        h_test = jnp.asarray(np.random.default_rng(1).normal(0, 0.2, (4, m.n)))
        def loss_fn(params):
            dh1 = m.dh(params, h_test, jnp.zeros(4), jnp.zeros(4), jnp.ones(4))
            h2 = h_test + 0.1 * dh1
            dh2 = m.dh(params, h2, jnp.zeros(4), jnp.zeros(4), jnp.ones(4))
            return jnp.mean(dh2[:, 0] ** 2)
        gL0 = np.asarray(jax.grad(loss_fn)(p)["L0"])
        assert np.linalg.norm(np.tril(gL0)) > 1e-6
    assert n_params(p) > 0


def test_node_affine_and_gru_variants():
    from lnnqgp.models import simulate
    m = build("NODE-affine", 3)
    p = m.init(jax.random.PRNGKey(0))
    p["f"] = [(w + 0.1, b + 0.05) for w, b in p["f"]]
    h = jax.random.normal(jax.random.PRNGKey(1), (4, 3)) * 0.1
    f = lambda s: m.dh(p, h, jnp.ones(4) * s, jnp.zeros(4), jnp.ones(4))
    assert np.allclose(np.asarray(f(2.0) - 2 * f(1.0) + f(0.0)), 0.0, atol=1e-6)
    for gname in ("GRU-rate", "GRU-K"):
        gm = build(gname, 16)
        gp = gm.init(jax.random.PRNGKey(0))
        chi, le = simulate(gm, gp, static_batch(20))
        assert np.all(np.isfinite(np.asarray(chi))) and np.all(np.isfinite(np.asarray(le)))
