"""NPB Major Revision Audit Part 1:
  - Major #5: Exact complete Jacobian linear response K_eff = K + dN_c/dh|_0 and c_eff = c + N(0)
              for all models (specifically fixing nonlinear collision networks KLTC-C / KLTC-MWC).
  - Major #2: Pure infinitesimal P_4 static relaxation test (g_4(0) = eps, chi(0) = 0) comparing
              exact LLQCD, unrestricted single-weight networks, unconstrained MW, and Gram-PSD MW.
  - Major #6: Short-time decay rate -G'(0)/G(0), time-window errors, and exact discrete spectral
              decomposition {w_a, lambda_a} of exact LLQCD vs learned models.
"""
import glob
import json
import os
import pickle
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import legendre as L
from scipy.linalg import expm, eigh

from lnnqgp.data_llqcd import ETA_S_LL, make_solver
from lnnqgp.flows import Flow
from lnnqgp.models import build, simulate
from lnnqgp.multiweight import moments_from_f

DS = 0.04
T1 = 60.0
EPS = 1e-4

STATIC = lambda t1: Flow(
    "static", 0.0, t1,
    a=lambda s: np.ones_like(np.asarray(s, float)),
    theta=lambda s: np.zeros_like(np.asarray(s, float)),
    sigma=lambda s: np.zeros_like(np.asarray(s, float)),
)


def exact_linearised_llqcd_l2(Lq):
    """Build exact discrete linearised leading-log Fokker-Planck operator in the l=2 sector
    on the radial momentum grid q, and eigendecompose in the equilibrium Bose-Einstein inner product."""
    nq, nu = Lq.nq, Lq.nu
    fbe = 1.0 / np.expm1(Lq.q)                   # (nq,)
    fbe2d = np.broadcast_to(fbe[:, None], (nq, nu)).copy()
    P2 = L.legval(Lq.u, [0, 0, 1])               # (nu,)
    P2_norm = np.sum(Lq.wu * P2**2)              # 2/5

    # Numerical Jacobian of collision operator in the l=2 radial subspace (T=1, S=1)
    # Perturbations df(q, u) = delta_phi(q) * f_BE(q)*(1+f_BE(q)) * P_2(u)
    w_be = Lq.q**2 * (Lq.V / (Lq.q**2)) * fbe * (1.0 + fbe)  # Wait: V = q^2 dq!
    # Exact discrete inner product weight matching Lq.norm * wu * V:
    # For Phi(q, u) = phi(q) P_2(u), <u, v>_BE = int dq q^2 f_BE(1+f_BE) u v = sum_i V_i f_BE_i (1+f_BE_i) u_i v_i
    w_rad = Lq.V * fbe * (1.0 + fbe)             # (nq,) > 0

    eps_fd = 1e-7
    L_mat = np.zeros((nq, nq), dtype=np.float64)
    C0, _, _ = Lq.collision(fbe2d)
    for j in range(nq):
        df = np.zeros((nq, nu), dtype=np.float64)
        df[j, :] = fbe[j] * (1.0 + fbe[j]) * P2
        Cp, _, _ = Lq.collision(fbe2d + eps_fd * df)
        Cm, _, _ = Lq.collision(fbe2d - eps_fd * df)
        dC = (Cp - Cm) / (2.0 * eps_fd)
        # Project onto P_2(u):
        dC_l2 = (dC @ (Lq.wu * P2)) / P2_norm     # radial part of dC
        # In Phi-variables: d(Phi)_i = dC_l2_i / (f_BE_i (1+f_BE_i))
        L_mat[:, j] = dC_l2 / (fbe * (1.0 + fbe))

    # In weighted inner product <u, v> = u^T diag(w_rad) v, operator A = -L_mat should be self-adjoint PSD:
    # Symmetrized operator S = W^{1/2} (-L_mat) W^{-1/2}
    sw = np.sqrt(w_rad)
    S_raw = (sw[:, None]) * (-L_mat) * (1.0 / sw[None, :])
    asym = np.linalg.norm(S_raw - S_raw.T) / np.linalg.norm(S_raw)
    S_sym = 0.5 * (S_raw + S_raw.T)
    evals, evecs = eigh(S_sym)

    # Free-streaming shear source in Phi_2: delta f = -P_2(u) * q * f_BE(1+f_BE) => phi_src(q) = -q
    # Observable chi = (g_2 / 10) = (1/10) * (5/2) * int du P_2 * int dq q^3 df / int dq q^3 f_BE
    # Note: int du P_2^2 = 2/5, so (5/2)*(2/5)/10 = 1/10, and int dq q^3 df = sum_i (q_i V_i) f_BE(1+f_BE) phi_i
    E_eq = np.sum(Lq.q * Lq.V * fbe)
    # G(t) = (1/10 / E_eq) * sum_i q_i V_i f_BE_i(1+f_BE_i) phi_i(t)
    #      = -(1 / (10 E_eq)) * (W^{1/2} q)^T exp(-S t) (W^{1/2} q)
    v = sw * Lq.q
    coeffs = evecs.T @ v                         # projection on each eigenmode
    weights = (coeffs**2) / (10.0 * E_eq)        # positive weights, sum_a weights_a = -G(0)
    G0_check = -np.sum(weights)

    # Convert rates to units of 1/tau_R_eq using exact discrete Kubo eta/s
    I0 = -np.sum(weights / evals)
    I1 = -np.sum(weights / (evals**2))
    # T = (eps_norm)^(1/4) for discrete equilibrium
    eps_eq, _, _, _ = Lq.moments(fbe2d, 1.0)
    T_eq = eps_eq**0.25
    eta_s = -(T_eq / 2.0) * I0
    tau_pi = I1 / I0
    tauR_eq = 5.0 * eta_s / T_eq
    lam_dimless = evals * tauR_eq
    w_norm = weights / np.sum(weights)
    gamma0_dimless = np.sum(w_norm * lam_dimless)  # = -tau_R G'(0) / G(0)

    return dict(
        asym_rel=float(asym),
        T_eq=float(T_eq),
        G0=float(G0_check),
        eta_s=float(eta_s),
        tau_pi=float(tau_pi),
        ratio=float(tau_pi * T_eq / eta_s),
        tauR_eq=float(tauR_eq),
        gamma0_dimless=float(gamma0_dimless),
        lam_min_dimless=float(lam_dimless[0]),
        lam_max_dimless=float(lam_dimless[-1]),
        evals_dimless=lam_dimless.tolist(),
        weights_norm=w_norm.tolist(),
    )


def exact_jacobian_response(model, params, eta, T_eq):
    """Compute COMPLETE linearised relaxation operator K_eff = -tau_R * d(dh/dt)/dh|_{h=0, sig=0}
    and COMPLETE impulse source c_eff = d(dh/dt)/d(sigma)|_{h=0, sig=0} via jax.jacfwd."""
    tauR_eq = 5.0 * eta / T_eq
    h0 = jnp.zeros((1, model.n), dtype=jnp.float64)
    z0 = jnp.zeros((1,), dtype=jnp.float64)
    t0 = jnp.array([tauR_eq], dtype=jnp.float64)

    def dh_h(h_vec):
        return model.dh(params, h_vec[None, :], z0, z0, t0)[0]

    def dh_sig(sig_val):
        return model.dh(params, h0, jnp.array([sig_val], dtype=jnp.float64), z0, t0)[0]

    J_h = np.asarray(jax.jacfwd(dh_h)(jnp.zeros(model.n, dtype=jnp.float64)), dtype=np.float64)
    c_eff = np.asarray(jax.jacfwd(dh_sig)(0.0), dtype=np.float64)
    K_eff = -tauR_eq * J_h

    # Evaluate G_jac(t) = e_0^T exp(-K_eff t / tauR_eq) c_eff
    t = DS * np.arange(int(round(T1 / DS)) + 1)
    e0 = np.zeros(model.n); e0[0] = 1.0
    # Compute via eigendecomposition or expm on grid
    G_jac = np.array([e0 @ expm(-K_eff * ti / tauR_eq) @ c_eff for ti in t])
    I0 = np.trapezoid(G_jac, t)
    I1 = np.trapezoid(t * G_jac, t)
    eta_s = -(T_eq / 2.0) * I0
    tau_pi = I1 / I0
    ratio = tau_pi * T_eq / eta_s
    G0 = float(e0 @ c_eff)
    # Short-time dimensionless slope -tau_R G'(0)/G(0) = (e_0^T K_eff c_eff) / (e_0^T c_eff)
    gamma0 = float((e0 @ (K_eff @ c_eff)) / G0) if abs(G0) > 1e-12 else np.nan
    evals_K, V_K = np.linalg.eig(K_eff)
    Vinv_K = np.linalg.inv(V_K)
    raw_w = (e0 @ V_K) * (Vinv_K @ c_eff) / G0 if abs(G0) > 1e-12 else np.zeros(model.n)
    active_mask = np.abs(raw_w) > 1e-4
    lam_min = float(np.min(np.real(evals_K)))
    lam_min_active = float(np.min(np.real(evals_K[active_mask]))) if np.any(active_mask) else lam_min
    return dict(
        K_eff=K_eff, c_eff=c_eff, t=t, G_jac=G_jac,
        G0=G0, eta_s=float(eta_s), tau_pi=float(tau_pi), ratio=float(ratio),
        G_min_rel=float(np.min(G_jac / G_jac[0])),
        gamma0_dimless=gamma0, lam_min_dimless=lam_min,
        lam_min_active=lam_min_active,
        evals_real=np.sort(np.real(evals_K)).tolist(),
    )


def spectrum_symmetric_or_gram(K_eff, c_eff, model_name):
    """Extract exact discrete spectral representation -G(t)/G(0) = sum_a w_a exp(-lam_a t/tau_R)
    for symmetric or Gram-metric PSD models (or general diagonalizable K_eff)."""
    evals, V = np.linalg.eig(K_eff)
    Vinv = np.linalg.inv(V)
    e0 = np.zeros(K_eff.shape[0]); e0[0] = 1.0
    # G(t) = sum_a (e0^T V[:,a]) (Vinv[a,:] c_eff) exp(-evals[a] t / tau_R)
    raw_w = (e0 @ V) * (Vinv @ c_eff)
    # Normalize by G(0) = e0^T c_eff
    G0 = float(e0 @ c_eff)
    norm_w = raw_w / G0
    # Sort by real part of eigenvalue
    order = np.argsort(np.real(evals))
    evals = evals[order]
    norm_w = norm_w[order]
    # Keep active modes (|w| > 1e-8)
    active = [
        dict(lam=float(np.real(ev)), lam_imag=float(np.imag(ev)),
             weight=float(np.real(w)), weight_imag=float(np.imag(w)))
        for ev, w in zip(evals, norm_w) if abs(w) > 1e-8
    ]
    return active


def run_p4_test(Lq):
    """Major #2: Pure infinitesimal P_4 static relaxation test (g_4(0) = eps, chi(0) = 0)."""
    t = np.linspace(0.0, 30.0, int(round(30.0 / DS)) + 1)
    fbe = np.ones(Lq.nu)[None, :] / np.expm1(Lq.q)[:, None]
    P4 = L.legval(Lq.u, [0, 0, 0, 0, 1])
    df4 = -P4[None, :] * (Lq.q[:, None] * fbe * (1.0 + fbe))

    # 1. Exact LLQCD solver
    sol = Lq.solve(STATIC(30.0), None, None, t, rtol=1e-10, atol=1e-14, f0=fbe + EPS * df4, lnS0=0.0)
    sol_eq = Lq.solve(STATIC(30.0), None, None, t, rtol=1e-10, atol=1e-14, f0=fbe, lnS0=0.0)
    G2_from_4_exact = (sol["chi"] - sol_eq["chi"]) / EPS
    G4_from_4_exact = (sol["g"][2] - sol_eq["g"][2]) / (10.0 * EPS)

    # Initial moments for neural models (raw perturbed minus equilibrium)
    mw_p = moments_from_f(Lq, fbe + EPS * df4, 1.0)
    mw_0 = moments_from_f(Lq, fbe, 1.0)
    eps_p, Ps_p, _, Fu_p = Lq.moments(fbe + EPS * df4, 1.0)
    eps_0, Ps_0, _, Fu_0 = Lq.moments(fbe, 1.0)
    g_p = Lq.legendre_g(Fu_p)[1:7] / 10.0
    g_0 = Lq.legendre_g(Fu_0)[1:7] / 10.0
    chi_p = 0.75 * (Ps_p / eps_p - 1.0 / 3.0)
    chi_0 = 0.75 * (Ps_0 / eps_0 - 1.0 / 3.0)
    le_p, le_0 = np.log(eps_p), np.log(eps_0)

    def make_static_batch(chi_val, le_val, g_vec, mw_arr):
        n_steps = len(t) - 1
        z = np.zeros((1, 2 * n_steps + 1))
        return {
            "chi": jnp.asarray(np.full((1, n_steps + 1), chi_val)),
            "lneps": jnp.asarray(np.full((1, n_steps + 1), le_val)),
            "a": jnp.ones((1, 2 * n_steps + 1)),
            "ath": jnp.asarray(z),
            "asg": jnp.asarray(z),
            "g0": jnp.asarray(g_vec[None]),
            "mw0": jnp.asarray(mw_arr[None]),
        }

    # Exact pure-P4 initial state (chi=0, g_4 = (g_p - g_0)[1], higher = 0)
    g_pure4 = np.zeros(6); g_pure4[1] = g_p[1] - g_0[1]
    mw_pure4 = np.zeros_like(mw_p); mw_pure4[:, 2] = mw_p[:, 2] - mw_0[:, 2]  # col 2 is g^(k)_4 / 10!
    b_p = make_static_batch(0.0, le_0, g_pure4, mw_pure4)
    b_0 = make_static_batch(0.0, le_0, np.zeros(6), np.zeros_like(mw_p))

    models_to_test = [
        ("KLTC-C-sym-fixcW", 5),
        ("KLTC-C-sym-fixcW", 3),
        ("KLTC-C-sym", 5),
        ("KLTC-C-lin", 5),
        ("KLTC-C", 5),
        ("KLTC-MW-w2345-a3", 15),
        ("KLTC-MWGPK-w2345-a3", 15),
        ("KLTC-MWGPCK-w2345-a3", 15),
        ("KLTC-MWGPMK-w2345-a3", 15),
    ]

    p4_results = {
        "t": t.tolist(),
        "exact_llqcd": dict(
            max_abs_G2_from_4=float(np.max(np.abs(G2_from_4_exact))),
            rel_leakage=float(np.max(np.abs(G2_from_4_exact)) / abs(G4_from_4_exact[0])),
            G4_0=float(G4_from_4_exact[0]),
            G2_from_4=G2_from_4_exact.tolist(),
            G4_from_4=G4_from_4_exact.tolist(),
        ),
        "models": {},
    }

    for mname, n in models_to_test:
        pattern = f"results/runs_llqcd/{mname}_n{n}_s*.json"
        jsons = sorted(glob.glob(pattern))
        if not jsons:
            continue
        meta0 = json.load(open(jsons[0]))
        real_name = re.sub(r"-ns[0-9.]+$", "", meta0["model"])
        m = build("KLTC-phys" if real_name == "RSH" else real_name, meta0["n"])
        seed_leaks = []
        seed_max_abs = []
        seed_k01 = []
        seed_off_l4 = []
        curves_24 = []
        curves_44 = []
        # Identify l=4 neuron indices in h
        if hasattr(m, "tmap"):
            l4_idx = [ni for (ni, _, slot) in m.tmap if slot == 2]
        else:
            l4_idx = [1] if m.n >= 2 else []
        for jf in jsons:
            pk = jf[:-5] + ".pkl"
            params = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(pk, "rb")))
            chi_out, _, h_out = simulate(m, params, b_p, ETA_S_LL, return_h=True)
            chi_eq, _, h_eq = simulate(m, params, b_0, ETA_S_LL, return_h=True)
            g24 = (np.asarray(chi_out[0]) - np.asarray(chi_eq[0])) / EPS
            g44 = (np.asarray(h_out[0, :, 1]) - np.asarray(h_eq[0, :, 1])) / EPS
            max_abs = float(np.max(np.abs(g24)))
            rel = max_abs / abs(g44[0])
            seed_max_abs.append(max_abs)
            seed_leaks.append(rel)
            curves_24.append(g24.tolist())
            curves_44.append(g44.tolist())
            # Also check exact K_eff[0, 1] / K_eff[0, 0] and max_{j in l=4} |K_eff[0, j]| / |K_eff[0, 0]|
            jr = exact_jacobian_response(m, params, ETA_S_LL, float(np.exp(le_0 / 4.0)))
            K_eff = jr["K_eff"]
            seed_k01.append(float(abs(K_eff[0, 1]) / abs(K_eff[0, 0])))
            seed_off_l4.append(float(max(abs(K_eff[0, j]) for j in l4_idx) / abs(K_eff[0, 0])))
        p4_results["models"][f"{mname}_n{n}"] = dict(
            seeds=len(jsons),
            max_abs_G2_from_4=[float(np.mean(seed_max_abs)), float(np.std(seed_max_abs))],
            rel_leakage=[float(np.mean(seed_leaks)), float(np.std(seed_leaks))],
            K01_over_K00=[float(np.mean(seed_k01)), float(np.std(seed_k01))],
            K_l2_l4_max_rel=[float(np.mean(seed_off_l4)), float(np.std(seed_off_l4))],
            G2_from_4_s0=curves_24[0],
            G4_from_4_s0=curves_44[0],
        )
        print(f"[P4 test] {mname}_n{n:2d}: max|G_2<-4|/|G_4(0)| = {np.mean(seed_leaks):.3e} +- {np.std(seed_leaks):.1e}  max|K_(2,4)/K_00| = {np.mean(seed_off_l4):.3e}")
    return p4_results


def run_jacobian_and_spectral_audit(Lq, exact_spec):
    """Major #5 + Major #6: exact Jacobian Kubo response across all training sets + spectral decomposition."""
    fbe2d = np.ones((Lq.nq, Lq.nu)) / np.expm1(Lq.q)[:, None]
    eps_0, _, _, _ = Lq.moments(fbe2d, 1.0)
    T_eq = float(eps_0**0.25)

    specs = [
        ("results/runs_llqcd", "bjorken"),
        ("results/runs_llqcd_static", "bjorken+static"),
        ("results/runs_llqcd_multigeom", "bjorken+random"),
        ("results/runs_llqcd_multigeom_static", "bjorken+random+static"),
        ("results/runs_llqcd_rev", "gubser"),
    ]
    targets = [
        ("KLTC-C-lin", 3), ("KLTC-C-lin", 5),
        ("KLTC-C-sym", 3), ("KLTC-C-sym", 5),
        ("KLTC-C-sym-fixc", 5), ("KLTC-C-sym-fixcW", 3), ("KLTC-C-sym-fixcW", 5),
        ("KLTC-C", 3), ("KLTC-C", 5),
        ("KLTC-MW-w345-a3", 11), ("KLTC-MW-w2345-a3", 15),
        ("KLTC-MWRKP-w345-a3", 11), ("KLTC-MWRP-w2345-a3", 15),
        ("KLTC-MWGPK-w2345-a3", 15), ("KLTC-MWGPCK-w2345-a3", 15), ("KLTC-MWGPMK-w2345-a3", 15),
    ]

    # Exact reference curve from linear_response_40x16.npz
    ref = np.load("results/linear_response_40x16.npz")
    t_ref, G_ref = ref["t"], ref["G2"]
    tauR_ref = exact_spec["tauR_eq"]

    jac_summary = {}
    spectral_details = {}

    for d, lab in specs:
        for mname, n in targets:
            jsons = sorted(glob.glob(f"{d}/{mname}_n{n}_s*.json"))
            if not jsons:
                continue
            meta0 = json.load(open(jsons[0]))
            real_name = re.sub(r"-ns[0-9.]+$", "", meta0["model"])
            m = build("KLTC-phys" if real_name == "RSH" else real_name, meta0["n"])
            rows = []
            for idx, jf in enumerate(jsons):
                pk = jf[:-5] + ".pkl"
                params = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(pk, "rb")))
                jr = exact_jacobian_response(m, params, ETA_S_LL, T_eq)
                # Check difference between K_eff and m.kmat(params), and c_eff vs m.source(params)
                k_diff = float(np.linalg.norm(jr["K_eff"] - np.asarray(m.kmat(params), dtype=np.float64))) if hasattr(m, "kmat") else np.nan
                c_diff = float(np.linalg.norm(jr["c_eff"] - np.asarray(m.source(params), dtype=np.float64))) if hasattr(m, "source") else np.nan
                # Compare G_jac(t) / G_jac(0) against exact G_ref(t) / G_ref(0) in 3 time windows
                t_norm = jr["t"] / tauR_ref
                G_mod_norm = jr["G_jac"] / jr["G_jac"][0]
                G_ex_norm = G_ref / G_ref[0]
                err_short = float(np.sqrt(np.mean((G_mod_norm[t_norm <= 1.0] - G_ex_norm[t_norm <= 1.0])**2)))
                err_mid = float(np.sqrt(np.mean((G_mod_norm[(t_norm >= 1.0) & (t_norm <= 6.0)] - G_ex_norm[(t_norm >= 1.0) & (t_norm <= 6.0)])**2)))
                err_long = float(np.sqrt(np.mean((G_mod_norm[(t_norm >= 6.0) & (t_norm <= 20.0)] - G_ex_norm[(t_norm >= 6.0) & (t_norm <= 20.0)])**2)))
                jr_short = dict(
                    eta_s=jr["eta_s"], tau_pi=jr["tau_pi"], ratio=jr["ratio"],
                    G_min_rel=jr["G_min_rel"], gamma0_dimless=jr["gamma0_dimless"],
                    lam_min_dimless=jr["lam_min_dimless"],
                    lam_min_active=jr["lam_min_active"],
                    err_short=err_short, err_mid=err_mid, err_long=err_long,
                    k_diff=k_diff, c_diff=c_diff,
                )
                rows.append(jr_short)
                if lab == "bjorken" and idx == 0:
                    spectral_details[f"{mname}_n{n}"] = dict(
                        G_jac=jr["G_jac"].tolist(),
                        gamma0_dimless=jr["gamma0_dimless"],
                        lam_min_dimless=jr["lam_min_dimless"],
                        lam_min_active=jr["lam_min_active"],
                        modes=spectrum_symmetric_or_gram(jr["K_eff"], jr["c_eff"], mname),
                        err_short=err_short, err_mid=err_mid, err_long=err_long,
                        k_diff=k_diff, c_diff=c_diff,
                    )
            key = f"{lab}|{mname}_n{n}"
            def ms(k):
                vals = np.array([r[k] for r in rows])
                return [float(vals.mean()), float(vals.std())]
            jac_summary[key] = dict(
                seeds=len(rows),
                eta_s=ms("eta_s"), tau_pi=ms("tau_pi"), ratio=ms("ratio"),
                G_min_rel=float(min(r["G_min_rel"] for r in rows)),
                gamma0_dimless=ms("gamma0_dimless"),
                lam_min_dimless=ms("lam_min_dimless"),
                lam_min_active=ms("lam_min_active"),
                err_short=ms("err_short"), err_mid=ms("err_mid"), err_long=ms("err_long"),
                k_diff_max=float(max(r["k_diff"] for r in rows)),
                c_diff_max=float(max(r["c_diff"] for r in rows)),
            )
            if mname in ("KLTC-C", "KLTC-C-lin", "KLTC-C-sym-fixcW", "KLTC-MWGPK-w2345-a3", "KLTC-MWGPCK-w2345-a3", "KLTC-MWGPMK-w2345-a3", "KLTC-MW-w345-a3", "KLTC-MW-w2345-a3", "KLTC-MWRKP-w345-a3", "KLTC-MWRP-w2345-a3"):
                s = jac_summary[key]
                print(f"[JAC] {key:46s} eta/s={s['eta_s'][0]:.4f}({s['eta_s'][1]:.4f})  ratio={s['ratio'][0]:7.3f}({s['ratio'][1]:.3f})  g0={s['gamma0_dimless'][0]:.3f}  lminA={s['lam_min_active'][0]:.3f}  minRel={s['G_min_rel']:+.4f}  dK={s['k_diff_max']:.2e}")

    # Also verify exact ODE finite-difference vs exact Jacobian on KLTC-C_n5 seed 0
    m = build("KLTC-C", 5)
    p = jax.tree_util.tree_map(jnp.asarray, pickle.load(open("results/runs_llqcd/KLTC-C_n5_s0.pkl", "rb")))
    jr = exact_jacobian_response(m, p, ETA_S_LL, T_eq)
    # Direct ODE integration from h(0) = eps * c_eff
    t = jr["t"]
    n_steps = len(t) - 1
    z = np.zeros((1, 2 * n_steps + 1))
    eps_small = 1e-6
    h_init = np.zeros((1, 6)); h_init[0, :5] = eps_small * jr["c_eff"]
    b_fd = {"chi": jnp.asarray(np.full((1, n_steps + 1), h_init[0, 0])),
            "lneps": jnp.asarray(np.full((1, n_steps + 1), np.log(eps_0))),
            "a": jnp.ones((1, 2 * n_steps + 1)), "ath": jnp.asarray(z), "asg": jnp.asarray(z),
            "g0": jnp.asarray(h_init)}
    chi_fd, _ = simulate(m, p, b_fd, ETA_S_LL)
    G_fd = np.asarray(chi_fd[0]) / eps_small
    max_diff = float(np.max(np.abs(G_fd - jr["G_jac"])))
    print(f"\n[VERIFY KLTC-C_n5 s0] max|G_ODE_FD - G_exact_Jac| = {max_diff:.3e}  (ratio_Jac={jr['ratio']:.4f}, K-only vs K_eff diff!)")
    # Compare K-only vs K_eff for KLTC-C_n5 s0
    K_only = np.asarray(m.kmat(p), dtype=np.float64)
    dNc_norm = float(np.linalg.norm(jr["K_eff"] - K_only))
    K_norm = float(np.linalg.norm(K_only))
    print(f"[VERIFY KLTC-C_n5 s0] ||dN_c/dh|_0|| = {dNc_norm:.4f}, ||K|| = {K_norm:.4f}, rel = {dNc_norm/K_norm:.3f}")

    return jac_summary, spectral_details, dict(max_diff_fd_vs_jac=max_diff, dNc_over_K=dNc_norm / K_norm)


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    Lq = make_solver()
    print("=== 1. Exact Discrete Linearised LLQCD Spectrum (l=2) ===")
    exact_spec = exact_linearised_llqcd_l2(Lq)
    print(f"asym={exact_spec['asym_rel']:.2e}, T={exact_spec['T_eq']:.6f}, G0={exact_spec['G0']:.6f}, "
          f"eta/s={exact_spec['eta_s']:.5f}, tau_pi T/(eta/s)={exact_spec['ratio']:.4f}, "
          f"gamma0={exact_spec['gamma0_dimless']:.4f}, lam_min={exact_spec['lam_min_dimless']:.4f}")

    print("\n=== 2. Pure Infinitesimal P_4 Rotational Symmetry Test ===")
    p4_res = run_p4_test(Lq)
    print(f"[P4 exact LLQCD] max|G_2<-4|/|G_4(0)| = {p4_res['exact_llqcd']['rel_leakage']:.3e}")

    print("\n=== 3. Exact Complete Jacobian Linear Response & Spectral Decomposition ===")
    jac_summary, spectral_details, verify_info = run_jacobian_and_spectral_audit(Lq, exact_spec)

    out = dict(
        exact_l2_spectrum=exact_spec,
        p4_test=p4_res,
        jacobian_summary=jac_summary,
        spectral_details=spectral_details,
        kltc_c_verify=verify_info,
    )
    with open("results/npb_audit_part1.json", "w") as f:
        json.dump(out, f, indent=1)
    print("\nSaved results/npb_audit_part1.json")
