"""Regression tests for Nuclear Physics B revision audits:
  - Complete-Jacobian equilibrium linearisation for nonlinear collision networks (K_eff = K + dN_c/dh|_0);
  - Exact zero P4 -> P2 linear rotational-symmetry leakage for Gram-metric multi-weight models;
  - Discrete self-adjointness of the linearised leading-log Fokker-Planck l=2 operator;
  - Energy conservation and boundary positivity of the gain-loss chemical relaxation proxy.
"""
import jax
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import legendre as L

from lnnqgp.data_llqcd import ETA_S_LL, XI_COLL, make_solver
from lnnqgp.llqcd import LLQCD
from lnnqgp.models import build, simulate


def test_complete_jacobian_includes_nonlinear_collision_net():
    """For KLTC-C with non-zero Nc weights, K_eff = -tauR * d(dh/dt)/dh|_0 differs from K alone
    and matches infinitesimal ODE evolution around equilibrium."""
    with jax.enable_x64():
        m = build("KLTC-C", 3)
        p = m.init(jax.random.PRNGKey(0))
        # Give last layer of Nc small non-zero weights so dN_c/dh|_0 != 0
        W_last, b_last = p["Nc"][-1]
        p["Nc"][-1] = (0.05 * jnp.ones_like(W_last), b_last)

        tauR_eq = 5.0 * ETA_S_LL
        z0 = jnp.zeros((1,), dtype=jnp.float64)
        t0 = jnp.array([tauR_eq], dtype=jnp.float64)
        J_h = np.asarray(jax.jacfwd(lambda hv: m.dh(p, hv[None, :], z0, z0, t0)[0])(
            jnp.zeros(m.n, dtype=jnp.float64)), dtype=np.float64)
        K_eff = -tauR_eq * J_h
        K_only = np.asarray(m.kmat(p), dtype=np.float64)
        assert np.linalg.norm(K_eff - K_only) > 1e-2

        # Check finite-difference agreement of dh/dt at tiny h
        eps = 1e-7
        v = jnp.array([0.3, -0.2, 0.1], dtype=jnp.float64)
        dh_fd = np.asarray(m.dh(p, (eps * v)[None, :], z0, z0, t0)[0]) / eps
        dh_lin = -(K_eff @ np.asarray(v)) / tauR_eq
        assert np.max(np.abs(dh_fd - dh_lin)) < 1e-7


def test_gram_psd_mw_zero_p4_leakage_and_exact_equilibrium_jacobian():
    """Gram-metric multi-weight models (with or without SO(3)-invariant chemistry gating) have
    strictly zero linear l=4 -> l=2 coupling and K_eff == K(0) at equilibrium."""
    with jax.enable_x64():
        for name in ("KLTC-MWGPK:w2345:a3", "KLTC-MWGPCK:w2345:a3", "KLTC-MWGPMK:w2345:a3"):
            m = build(name, 15)
            p = m.init(jax.random.PRNGKey(1))
            # Perturb all lower-triangular and chemistry-gate parameters away from identity/zero
            for k in list(p.keys()):
                if k.startswith("L"):
                    p[k] = p[k] + 0.15 * jnp.tril(jnp.ones_like(p[k]))
                elif k.startswith(("vg", "Vg")):
                    p[k] = jnp.ones_like(p[k]) * 0.3

            tauR_eq = 5.0 * ETA_S_LL
            z0 = jnp.zeros((1,), dtype=jnp.float64)
            t0 = jnp.array([tauR_eq], dtype=jnp.float64)
            J_h = np.asarray(jax.jacfwd(lambda hv: m.dh(p, hv[None, :], z0, z0, t0)[0])(
                jnp.zeros(m.n, dtype=jnp.float64)), dtype=np.float64)
            K_eff = -tauR_eq * J_h
            K_eq = np.asarray(m.kmat(p), dtype=np.float64)
            assert np.max(np.abs(K_eff - K_eq)) < 1e-13

            # Pure P_4 static evolution gives strictly zero chi(t)
            n_steps = 50
            z = np.zeros((1, 2 * n_steps + 1))
            mw4 = np.zeros((1, 4, 4))
            mw4[0, :, 2] = 1e-4  # l=4 slot only across all 4 weights
            b = {"chi": jnp.zeros((1, n_steps + 1)), "lneps": jnp.zeros((1, n_steps + 1)),
                 "a": jnp.ones((1, 2 * n_steps + 1)), "ath": jnp.asarray(z), "asg": jnp.asarray(z),
                 "mw0": jnp.asarray(mw4)}
            chi_out, _ = simulate(m, p, b, ETA_S_LL)
            assert float(np.max(np.abs(np.asarray(chi_out)))) < 1e-15


def test_llqcd_linearised_l2_self_adjoint_and_kubo_ratio():
    """The discrete linearised leading-log Fokker-Planck operator in l=2 is self-adjoint in the
    discrete Bose-Einstein inner product and yields tau_pi T / (eta/s) ~ 6.326."""
    Lq = make_solver(40, 16, 30.0, chem=1.0)
    fbe = 1.0 / np.expm1(Lq.q)
    fbe2d = np.broadcast_to(fbe[:, None], (Lq.nq, Lq.nu)).copy()
    P2 = L.legval(Lq.u, [0, 0, 1])
    P2_norm = np.sum(Lq.wu * P2**2)
    w_rad = Lq.V * fbe * (1.0 + fbe)
    eps_fd = 1e-7
    L2 = np.zeros((Lq.nq, Lq.nq))
    for j in range(Lq.nq):
        df = np.zeros((Lq.nq, Lq.nu))
        df[j, :] = fbe[j] * (1.0 + fbe[j]) * P2
        Cp, _, _ = Lq.collision(fbe2d + eps_fd * df)
        Cm, _, _ = Lq.collision(fbe2d - eps_fd * df)
        L2[:, j] = (((Cp - Cm) / (2.0 * eps_fd)) @ (Lq.wu * P2) / P2_norm) / (fbe * (1.0 + fbe))
    sw = np.sqrt(w_rad)
    S = sw[:, None] * (-L2) / sw[None, :]
    asym = np.linalg.norm(S - S.T) / np.linalg.norm(S)
    assert asym < 1e-8
    evals, evecs = np.linalg.eigh(0.5 * (S + S.T))
    E_eq = np.sum(Lq.q * Lq.V * fbe)
    weights = (evecs.T @ (sw * Lq.q))**2 / (10.0 * E_eq)
    I0 = -np.sum(weights / evals)
    I1 = -np.sum(weights / evals**2)
    eps_eq, _, _, _ = Lq.moments(fbe2d, 1.0)
    T_eq = float(eps_eq**0.25)
    eta_s = -(T_eq / 2.0) * I0
    ratio = (I1 / I0) * T_eq / eta_s
    assert 0.195 < eta_s < 0.205
    assert 6.28 < ratio < 6.36


def test_positivity_preserving_chemical_proxy_conserves_energy():
    """Gain-loss chemical relaxation C_chem^pos conserves discrete energy and is >= 0 wherever f=0."""
    Lq = LLQCD(nq=40, nu=16, qmax=30.0, xi=XI_COLL, chem=1.0, eta_ref=ETA_S_LL)
    f = np.exp(-10.0 * Lq.u[None, :]**2) / np.expm1(0.7 * Lq.q)[:, None]
    f[5, 0] = 0.0  # depleted pole cell
    fbar = 0.5 * (f @ Lq.wu)
    T = Lq.landau_T(fbar)
    fbe = 1.0 / np.expm1(Lq.q / T)
    rate = T / (5.0 * Lq.eta_ref * Lq.chem)
    gain = np.maximum(fbe - fbar, 0.0)[:, None] * np.ones(Lq.nu)[None, :]
    loss = np.where(fbar > fbe, (fbar - fbe) / np.maximum(fbar, 1e-300), 0.0)[:, None] * f
    C_pos = rate * (gain - loss)
    dE = Lq.norm * np.sum(Lq.wu[None, :] * (Lq.q * Lq.V)[:, None] * C_pos)
    assert abs(dE) < 1e-12
    assert C_pos[5, 0] >= 0.0


def test_network_response_flags_unstable_active_mode():
    """An active shear eigenvalue with Re(lambda) <= 0 must be flagged non-convergent (NaN Kubo)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("network_response", "scripts/network_response.py")
    nr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nr)
    with jax.enable_x64():
        m = build("KLTC-C-lin", 3)
        p = m.init(jax.random.PRNGKey(0))
        # Make the l=2 shear mode unstable (lambda_0 = -0.01 < 0)
        p["K"] = jnp.diag(jnp.array([-0.01, 1.0, 1.0], dtype=jnp.float64))
        out = nr.run(m, p, ETA_S_LL)
        assert out["kubo_convergent"] is False
        assert out["lam_min_active"] < 0.0
        assert np.isnan(out["eta_s_src"]) and np.isnan(out["ratio_src"])


def test_network_response_handles_decoupled_conserved_zero_mode():
    """A decoupled zero eigenvalue in K_0 (gluon-number conservation) must not break active l=2 Kubo."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("network_response", "scripts/network_response.py")
    nr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nr)
    with jax.enable_x64():
        m = build("KLTC-MWGPCK:w2345:a3", 15)
        p = m.init(jax.random.PRNGKey(0))
        # Zero out one row of L0 so K_0 has an exact conserved zero mode while K_2 = I remains positive
        p["L0"] = p["L0"].at[0, :].set(0.0)
        out = nr.run(m, p, ETA_S_LL)
        assert out["kubo_convergent"] is True
        assert abs(out["eta_s_src"] - ETA_S_LL) < 1e-6
        assert abs(out["ratio_src"] - 5.0) < 1e-6


def test_mwgpck_conserved_exact_gluon_number_invariance():
    """Structurally projecting K_0 orthogonal to G_0^{1/2} e_{k=2} enforces e_{k=2}^T K_0 = 0
    and exact comoving gluon-number conservation N(t) = const to machine precision."""
    import importlib.util, sys
    if "scripts" not in sys.path:
        sys.path.insert(0, "scripts")
    spec = importlib.util.spec_from_file_location("part5b", "scripts/npb_audit_part5b_conservation_and_stats.py")
    p5b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p5b)
    with jax.enable_x64():
        m = p5b.build_mwgpck_conserved((2, 3, 4, 5), 3, chem_gate="scalar")
        p = m.init(jax.random.PRNGKey(2))
        p["L0"] = p["L0"] + 0.35 * jnp.tril(jnp.ones_like(p["L0"]))
        K = np.asarray(m.kmat(p), dtype=np.float64)
        l0 = [t[0] for t in m.tmap if t[2] == 0]
        K0 = K[np.ix_(l0, l0)]
        assert np.linalg.norm(K0[0, :]) < 1e-14
        # Static chemically perturbed state preserves r_2(t) = r_2(0) identically
        n_steps = 40
        z = np.zeros((1, 2 * n_steps + 1))
        mw0 = np.zeros((1, 4, 4))
        mw0[0, 0, 0] = -0.4  # r_2(0) != 0
        mw0[0, 2, 0] = 0.25  # r_4(0) != 0
        mw0[0, 3, 0] = 0.30  # r_5(0) != 0
        b = {"chi": jnp.zeros((1, n_steps + 1)), "lneps": jnp.zeros((1, n_steps + 1)),
             "a": jnp.ones((1, 2 * n_steps + 1)), "ath": jnp.asarray(z), "asg": jnp.asarray(z),
             "mw0": jnp.asarray(mw0)}
        _, _, h = simulate(m, p, b, ETA_S_LL, return_h=True)
        r2_traj = np.asarray(h[0, :, l0[0]])
        assert float(np.max(np.abs(r2_traj - (-0.4)))) < 1e-14


def test_conserved_nullspace_tangent_to_be_equilibrium_curve():
    """The G_0-symmetric number-conserving nullspace span(G_0 e_{k=2}) equals the exact continuum
    tangent dr_eq/d(mu/T)|_{mu=0} to machine precision, while the nonlinear Bose-Einstein curve
    r_eq(mu) curves progressively away from this linear nullspace at finite negative mu/T."""
    from scipy.special import zeta
    from lnnqgp.multiweight import be_gram_chem
    G0, _, _ = be_gram_chem((2, 3, 4, 5))
    v_lin = G0 @ np.array([1.0, 0.0, 0.0])
    v_lin = v_lin / np.linalg.norm(v_lin)
    d_exact = np.array([zeta(k) / zeta(k + 1) - 0.25 * (k + 1) * zeta(3) / zeta(4) for k in (2, 4, 5)])
    d_exact = d_exact / np.linalg.norm(d_exact)
    assert np.linalg.norm(v_lin - d_exact) < 1e-14

    # Continuum polylogarithm moments Li_{k+1}(e^{mu_t}) = sum_{m>=1} e^{m mu_t} / m^{k+1}
    m_idx = np.arange(1, 20001, dtype=np.float64)
    sins = []
    for mu_t in (-0.01, -0.50, -2.00):
        z_pow = np.exp(m_idx * mu_t)
        li4 = float(np.sum(z_pow / (m_idx**4)))
        r_eq = np.array([
            np.log(float(np.sum(z_pow / (m_idx**(k + 1)))) / zeta(k + 1)) - 0.25 * (k + 1) * np.log(li4 / zeta(4))
            for k in (2, 4, 5)
        ])
        r_hat = r_eq / np.linalg.norm(r_eq)
        sins.append(float(np.sqrt(max(0.0, 1.0 - np.dot(r_hat, v_lin)**2))))
    assert sins[0] < 0.02              # tangent as mu -> 0^-
    assert sins[0] < sins[1] < sins[2]  # nonlinear departure grows with |mu|/T
    assert sins[2] > 0.12


def test_static_anisotropic_nonlinear_scalar_angular_coupling():
    """A strictly positive static state f_BE(q)[1 + a P_2(u)] has r(0) = 0 identically, yet
    nonlinear Bose-enhancement scattering generates nonzero O(a^2) isotropic moments r_4, r_5
    while conserving r_2 in pure elastic scattering."""
    from lnnqgp.data import _grid
    from lnnqgp.flows import Flow
    Lq = make_solver(40, 16, 30.0, chem=0.0)
    P2 = 1.5 * Lq.u**2 - 0.5
    fbe = 1.0 / np.expm1(Lq.q)
    eps_eq, _, _, _ = Lq.moments(np.broadcast_to(fbe[:, None], (Lq.nq, Lq.nu)), 1.0)
    lnS0 = 0.25 * np.log(1.0 / eps_eq)
    s_st, _ = _grid(0.0, 4.0)
    fl_st = Flow(name="static", s0=0.0, s1=4.0, a=lambda s: np.ones_like(s),
                 theta=lambda s: np.zeros_like(s), sigma=lambda s: np.zeros_like(s))
    r5_max = []
    for a in (0.2, 0.4):
        f0 = fbe[:, None] * (1.0 + a * P2)[None, :]
        assert float(np.min(f0)) > 0.0
        sol = Lq.solve(fl_st, 1.0, 0.0, s_st, dense_jac=True, mw=True, f0=f0, lnS0=lnS0)
        r_tr = sol["mw"][:, [0, 2, 3], 0]
        assert float(np.max(np.abs(r_tr[:, 0] - r_tr[0, 0]))) < 1e-10  # exact elastic r_2 conservation
        r5_max.append(float(np.max(np.abs(r_tr[:, 2] - r_tr[0, 2]))))
    assert r5_max[0] > 1e-5
    # Verify quadratic scaling r5_max(0.4) / r5_max(0.2) ~ 4.0
    assert 3.8 < (r5_max[1] / r5_max[0]) < 4.2


def test_discrete_vs_continuum_gram_and_shear_source_identity():
    """Discrete Bose-Einstein Gram matrix G_d on the production 40x16 grid matches analytic G_c
    within 1%, and the discrete shear-source identity holds to < 0.2% for IR-regular k=(3,4,5)."""
    from lnnqgp.multiweight import be_gram
    Lq = make_solver(40, 16, 30.0, chem=1.0)
    fbe = 1.0 / np.expm1(Lq.q)
    w_rad = Lq.V * fbe * (1.0 + fbe)
    ws = (3, 4, 5)
    phis = np.stack([Lq.q**(k - 2) / (10.0 * np.sum((Lq.q**(k - 2)) * Lq.V * fbe)) for k in ws], axis=0)
    G_d = 0.5 * (((phis * w_rad[None, :]) @ phis.T) + ((phis * w_rad[None, :]) @ phis.T).T)
    G_c, _, _, _ = be_gram(ws)
    assert np.linalg.norm(G_d - G_c) / np.linalg.norm(G_c) < 0.01
    a3_d = 1.0 / (10.0 * np.sum(Lq.q * Lq.V * fbe))
    c2_d = -G_d[:, 0] / a3_d
    c2_an = np.array([-0.4, -0.5, -0.6])
    assert np.linalg.norm(c2_d - c2_an) / np.linalg.norm(c2_an) < 2e-3
