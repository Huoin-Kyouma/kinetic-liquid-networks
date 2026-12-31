"""NPB Major Revision Audit Part 3a+3b (fast, <30s):
  - Major #7a: Leading-log second-order hydrodynamics (LL-DNMR and LL-BRSSS) using exact leading-log
               (eta/s, tau_pi, tau_pipi = 2 lambda_1 / eta) extracted directly from the LLQCD solver.
  - Major #7b: Exact analytical Galerkin projection (MW-Galerkin) of the discrete linearised LLQCD
               collision operator onto the 4-weight Bose-Einstein moment basis (0 trainable params).
"""
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from numpy.polynomial import legendre as L
from scipy.linalg import cholesky, eigh, expm

from lnnqgp.data import load_all
from lnnqgp.data_llqcd import ETA_S_LL, make_solver
from lnnqgp.flows import bjorken
from lnnqgp.models import Model, build, simulate
from lnnqgp.multiweight import be_gram, be_gram_chem

DS = 0.04


def extract_ll_transport_coeffs(nq=40, nu=16, qmax=30.0, chem=1.0):
    """Exact discrete Chapman-Enskog extraction of leading-log (eta/s, tau_pi, tau_pipi, lambda_1)
    directly from the discrete LLQCD operator (no slow BDF integration needed!):
      O(sigma):   L_2 f_1^(2) = -S[f_BE]_2                     -> eta/s = -(T/2) chi_1
      O(sigma^2): L_2 f_2^(2) = -(S'[f_BE] f_1 + C_quad[f_1])_2 -> tau_pipi = -2 chi_2 / chi_1
    Also computes exact Kubo tau_pi from eigen-decomposition of L_2."""
    t_s = time.time()
    Lq = make_solver(nq=nq, nu=nu, qmax=qmax, chem=chem)
    fbe = 1.0 / np.expm1(Lq.q)
    fbe2d = np.broadcast_to(fbe[:, None], (nq, nu)).copy()
    P2 = L.legval(Lq.u, [0, 0, 1])
    P2_norm = np.sum(Lq.wu * P2**2)
    w_rad = Lq.V * fbe * (1.0 + fbe)
    eps_eq, _, _, _ = Lq.moments(fbe2d, 1.0)
    T_eq = float(eps_eq**0.25)
    E_eq = np.sum(Lq.q * Lq.V * fbe)

    # 1. Exact discrete linearised collision operator L_2 in f-space: dC_l2 = L2_f @ df_l2
    eps_fd = 1e-7
    L2_phi = np.zeros((nq, nq))
    for j in range(nq):
        df = np.zeros((nq, nu))
        df[j, :] = fbe[j] * (1.0 + fbe[j]) * P2
        Cp, _, _ = Lq.collision(fbe2d + eps_fd * df)
        Cm, _, _ = Lq.collision(fbe2d - eps_fd * df)
        dC_l2 = ((Cp - Cm) / (2.0 * eps_fd)) @ (Lq.wu * P2) / P2_norm
        L2_phi[:, j] = dC_l2 / (fbe * (1.0 + fbe))

    # Kubo eta/s and tau_pi from analytical free-streaming source phi_src = -q
    sw = np.sqrt(w_rad)
    S_raw = sw[:, None] * (-L2_phi) / sw[None, :]
    S_sym = 0.5 * (S_raw + S_raw.T)
    evals, evecs = eigh(S_sym)
    weights = (evecs.T @ (sw * Lq.q))**2 / (10.0 * E_eq)
    I0_kubo = -np.sum(weights / evals)
    I1_kubo = -np.sum(weights / evals**2)
    eta_s_kubo = float(-(T_eq / 2.0) * I0_kubo)
    tau_pi = float(I1_kubo / I0_kubo)
    R_pi = float(tau_pi * T_eq / eta_s_kubo)

    # 2. Exact discrete O(sigma) Chapman-Enskog solution f_1 = phi_1(q) f_BE(1+f_BE) P_2(u)
    #    using the discrete free_streaming operator S[f_BE]_2
    S0_l2 = (Lq.free_streaming(fbe2d, 1.0) @ (Lq.wu * P2)) / P2_norm
    rhs1_phi = -S0_l2 / (fbe * (1.0 + fbe))
    phi1 = np.linalg.solve(L2_phi, rhs1_phi)
    f1_2d = (phi1 * fbe * (1.0 + fbe))[:, None] * P2[None, :]
    # Observable chi_1 = (1/(10 E_eq)) sum_i q_i V_i f1_rad_i
    chi1 = float(np.sum(Lq.q * Lq.V * (phi1 * fbe * (1.0 + fbe))) / (10.0 * E_eq))
    eta_s_ce = float(-(T_eq / 2.0) * chi1)

    # 3. Exact discrete O(sigma^2) Chapman-Enskog solution in l=2:
    #    L_2 f_2^(2) = -( S'[f_BE] f_1 + C_quad[f_1, f_1] )_2
    #    Scale eps2 so perturbation eps2 * |f1| / f_BE <= 1e-4 everywhere
    max_rel = float(np.max(np.abs(phi1 * (1.0 + fbe))))
    eps2 = 1e-4 / max(max_rel, 1.0)
    # Linearised free-streaming acting on f_1:
    Sp = Lq.free_streaming(fbe2d + eps2 * f1_2d, 1.0)
    Sm = Lq.free_streaming(fbe2d - eps2 * f1_2d, 1.0)
    Sf1_l2 = (((Sp - Sm) / (2.0 * eps2)) @ (Lq.wu * P2)) / P2_norm
    # Quadratic collision term C_quad[f_1, f_1] = (1/2) d^2/de^2 C[f_BE + e f_1]:
    C0, _, _ = Lq.collision(fbe2d)
    Cp, _, _ = Lq.collision(fbe2d + eps2 * f1_2d)
    Cm, _, _ = Lq.collision(fbe2d - eps2 * f1_2d)
    Cquad_l2 = (((Cp - 2.0 * C0 + Cm) / (2.0 * eps2**2)) @ (Lq.wu * P2)) / P2_norm

    # Note: in free_streaming, S[f_1] has the exact kinematic term; also check with/without C_quad!
    rhs2_phi = -(Sf1_l2 + Cquad_l2) / (fbe * (1.0 + fbe))
    phi2 = np.linalg.solve(L2_phi, rhs2_phi)
    chi2 = float(np.sum(Lq.q * Lq.V * (phi2 * fbe * (1.0 + fbe))) / (10.0 * E_eq))
    tau_pipi = float(-2.0 * chi2 / chi1)
    tau_pipi_over_taupi = float(tau_pipi / tau_pi)
    lam1_over_eta_taupi = 0.5 * tau_pipi_over_taupi

    # Also compute the free-streaming-only piece vs nonlinear-collision piece of tau_pipi!
    phi2_fs = np.linalg.solve(L2_phi, -Sf1_l2 / (fbe * (1.0 + fbe)))
    chi2_fs = float(np.sum(Lq.q * Lq.V * (phi2_fs * fbe * (1.0 + fbe))) / (10.0 * E_eq))
    tau_pipi_fs_only = float(-2.0 * chi2_fs / chi1)

    print(f"    [CE {nq}x{nu} chem={chem}] eta/s(Kubo)={eta_s_kubo:.5f}, eta/s(CE)={eta_s_ce:.5f}, "
          f"R_pi={R_pi:.4f}, tau_pipi/tau_pi={tau_pipi_over_taupi:.4f} (FS-only={tau_pipi_fs_only/tau_pi:.4f}), "
          f"lam1/(eta tau_pi)={lam1_over_eta_taupi:.4f} ({time.time()-t_s:.2f}s)", flush=True)

    return dict(
        grid=[nq, nu, qmax], chem=chem,
        eta_s=eta_s_kubo, eta_s_ce=eta_s_ce,
        tau_pi_T=float(tau_pi * T_eq), R_pi=R_pi,
        tau_pipi_T=float(tau_pipi * T_eq),
        tau_pipi_over_taupi=tau_pipi_over_taupi,
        tau_pipi_fs_only_over_taupi=float(tau_pipi_fs_only / tau_pi),
        lam1_over_eta_taupi=lam1_over_eta_taupi,
    )


def build_ll_hydro(kind, eta_s, R_pi, tau_pipi_over_taupi):
    scale_taupi = (R_pi * eta_s) / (5.0 * ETA_S_LL)
    c_src = -2.0 / R_pi
    lam_dnmr = 0.5 * tau_pipi_over_taupi
    c_brsss = 0.25 * tau_pipi_over_taupi * R_pi

    def dh(p, h, sig, th, tauR):
        chi = h[:, :1]
        tau_pi = scale_taupi * tauR[:, None]
        if kind == "LL-DNMR":
            return -chi / tau_pi + sig[:, None] * (c_src - lam_dnmr * chi + 2.0 * chi**2)
        elif kind == "LL-BRSSS":
            return (-chi + c_brsss * chi**2) / tau_pi + sig[:, None] * (c_src + 2.0 * chi**2)
        raise ValueError(kind)

    return Model(kind, 1, lambda k: {}, lambda p, c: c[:, None], dh=dh, kind="fixed")


def build_mw_galerkin(Lq, weights=(2, 3, 4, 5), use_cont_gram=True):
    nq, nu = Lq.nq, Lq.nu
    fbe = 1.0 / np.expm1(Lq.q)
    fbe2d = np.broadcast_to(fbe[:, None], (nq, nu)).copy()
    eps_eq, _, _, _ = Lq.moments(fbe2d, 1.0)
    T_eq = float(eps_eq**0.25)
    tauR_eq = 5.0 * ETA_S_LL / T_eq
    w_rad = Lq.V * fbe * (1.0 + fbe)
    ws = tuple(weights)
    nw = len(ws)

    phi = np.zeros((nw, nq))
    for i, k in enumerate(ws):
        denom = 10.0 * np.sum((Lq.q**(k - 2)) * Lq.V * fbe)
        phi[i] = (Lq.q**(k - 2)) / denom
    G_disc = 0.5 * ((phi * w_rad[None, :]) @ phi.T + ((phi * w_rad[None, :]) @ phi.T).T)
    G_cont, _, _, _ = be_gram(ws)
    rel_gram_diff = float(np.linalg.norm(G_disc - G_cont) / np.linalg.norm(G_cont))

    j3 = ws.index(3)
    oth = [i for i in range(nw) if i != j3]
    phi0 = np.array([phi[i] - (G_disc[i, j3] / G_disc[j3, j3]) * phi[j3] for i in oth])
    G0_disc = 0.5 * ((phi0 * w_rad[None, :]) @ phi0.T + ((phi0 * w_rad[None, :]) @ phi0.T).T)
    G0_cont, _, _ = be_gram_chem(ws)

    eps_fd = 1e-7
    L_params = {}
    asym_blocks = {}
    for ell in (0, 2, 4, 6):
        Pl = L.legval(Lq.u, np.eye(ell + 1)[ell])
        Pl_norm = np.sum(Lq.wu * Pl**2)
        basis = phi0 if ell == 0 else phi
        nb = basis.shape[0]
        M = np.zeros((nb, nb))
        for j in range(nb):
            df = (basis[j] * fbe * (1.0 + fbe))[:, None] * Pl[None, :]
            scale = eps_fd / max(float(np.max(np.abs(basis[j]))), 1e-12)
            Cp_el, _, _ = Lq.collision(fbe2d + scale * df)
            Cm_el, _, _ = Lq.collision(fbe2d - scale * df)
            Cp = Cp_el + (Lq.chemistry(fbe2d + scale * df) if ell == 0 else 0.0)
            Cm = Cm_el + (Lq.chemistry(fbe2d - scale * df) if ell == 0 else 0.0)
            dC_rad = (((Cp - Cm) / (2.0 * scale)) @ (Lq.wu * Pl)) / Pl_norm
            for i in range(nb):
                M[i, j] = -np.sum(Lq.V * basis[i] * dC_rad)
        asym_blocks[ell] = float(np.linalg.norm(M - M.T) / max(np.linalg.norm(M), 1e-30))
        M_sym = 0.5 * (M + M.T)
        G_use = (G0_cont if use_cont_gram else G0_disc) if ell == 0 else (G_cont if use_cont_gram else G_disc)
        ev_g, V_g = eigh(G_use)
        Gih = (V_g / np.sqrt(ev_g)) @ V_g.T
        A_sym = 0.5 * (tauR_eq * (Gih @ M_sym @ Gih) + (tauR_eq * (Gih @ M_sym @ Gih)).T)
        ev_a, V_a = eigh(A_sym)
        A_pd = (V_a * np.maximum(ev_a, 1e-12)) @ V_a.T
        L_params[f"L{ell}"] = jnp.asarray(cholesky(A_pd, lower=True), dtype=jnp.float64)

    m_gal = build("KLTC-MWGPK:w2345:a3", 15)
    K_full = np.asarray(m_gal.kmat(L_params), dtype=np.float64)
    c_full = np.asarray(m_gal.source(L_params), dtype=np.float64)
    e0 = np.zeros(15); e0[0] = 1.0
    t = DS * np.arange(int(round(60.0 / DS)) + 1)
    G_gal = np.array([e0 @ expm(-K_full * ti / tauR_eq) @ c_full for ti in t])
    I0, I1 = np.trapezoid(G_gal, t), np.trapezoid(t * G_gal, t)
    eta_gal = float(-(T_eq / 2.0) * I0)
    tau_pi_gal = float(I1 / I0)
    ratio_gal = float(tau_pi_gal * T_eq / eta_gal)
    gamma0_gal = float((e0 @ (K_full @ c_full)) / (e0 @ c_full))

    # Compare against exact linear_response_40x16.npz in 3 time windows
    ref = np.load("results/linear_response_40x16.npz")
    G_ref = ref["G2"]
    t_norm = t / (5.0 * 0.19925 / T_eq)
    Gm, Ge = G_gal / G_gal[0], G_ref / G_ref[0]
    err_short = float(np.sqrt(np.mean((Gm[t_norm <= 1.0] - Ge[t_norm <= 1.0])**2)))
    err_mid = float(np.sqrt(np.mean((Gm[(t_norm >= 1.0) & (t_norm <= 6.0)] - Ge[(t_norm >= 1.0) & (t_norm <= 6.0)])**2)))
    err_long = float(np.sqrt(np.mean((Gm[(t_norm >= 6.0) & (t_norm <= 20.0)] - Ge[(t_norm >= 6.0) & (t_norm <= 20.0)])**2)))

    ev, V = np.linalg.eig(K_full)
    Vinv = np.linalg.inv(V)
    w_raw = (e0 @ V) * (Vinv @ c_full) / float(e0 @ c_full)
    order = np.argsort(np.real(ev))
    modes = [dict(lam=float(np.real(ev[i])), weight=float(np.real(w_raw[i])))
             for i in order if abs(w_raw[i]) > 1e-6]

    # Record max eigenvalue per harmonic block (stiffness diagnostic!)
    block_eigs = {}
    for ell in (0, 2, 4, 6):
        Lm = np.asarray(L_params[f"L{ell}"])
        ev_b = np.linalg.eigvalsh(Lm @ Lm.T)
        block_eigs[f"l={ell}"] = [float(x) for x in ev_b]

    info = dict(
        rel_gram_disc_vs_cont=rel_gram_diff,
        asym_blocks={str(k): v for k, v in asym_blocks.items()},
        block_eigs=block_eigs,
        eta_s=eta_gal, tau_pi=tau_pi_gal, ratio=ratio_gal,
        gamma0_dimless=gamma0_gal, lam_min_active=float(min(md["lam"] for md in modes)),
        err_short=err_short, err_mid=err_mid, err_long=err_long,
        modes=modes, G_gal=G_gal.tolist(),
    )
    return m_gal, L_params, info


def eval_ode_bdf(model, params, ds, splits=("test_bjorken", "test_gubser", "test_synthetic")):
    """Fast pure-NumPy stiff-safe implicit BDF integration of a KLTC-MWGPK model (no JAX dispatch overhead)."""
    from scipy.integrate import solve_ivp
    from lnnqgp.multiweight import kin_matrix, rs_table
    TOL = 1e-6
    K_np = np.asarray(model.kmat(params), dtype=np.float64)
    ws = model.weights
    n_ang = model.n_ang
    others = [k for k in ws if k != 3]
    blocks = [(3, 0, False)]
    idx = n_ang
    for k in others:
        blocks.append((k, idx, True))
        idx += 1 + n_ang
    Ms = {k: kin_matrix(k, n_ang + 2) for k in ws}
    tabs = {k: rs_table(k) for k in ws}
    kin = {k: (Ms[k][1:n_ang + 1, 0] / 10.0, Ms[k][1:n_ang + 1, 1:n_ang + 1], Ms[k][n_ang, n_ang + 1], Ms[k][0, 1]) for k in ws}

    def dh_np(h, sig, tauR):
        chi = h[0]
        fs = np.empty_like(h)
        for k, st, hr in blocks:
            ck, Wk, m_cl, m01 = kin[k]
            a = st + (1 if hr else 0)
            g = h[a:a + n_ang]
            tab = tabs[k]
            cl = m_cl * np.interp(g[0], tab[:, 0], tab[:, n_ang])
            dr = ck + Wk @ g - 10.0 * m01 * g[0] * g
            dr[n_ang - 1] += cl
            if hr:
                fs[st] = 10.0 * m01 * g[0] + 0.5 * (k + 1) * chi
            fs[a:a + n_ang] = dr
        return sig * fs - (K_np @ h) / tauR

    out = {}
    for sp in splits:
        if sp not in ds:
            continue
        d = ds[sp]
        B, N = d["chi"].shape
        s_grid = DS * np.arange(N)
        s_half = 0.5 * DS * np.arange(2 * N - 1)
        x0_all = d["mw0"]
        h0_all = np.asarray(model.init_state(params, jnp.asarray(x0_all, dtype=jnp.float64)), dtype=np.float64)
        chi_p = np.full((B, N), np.nan)
        le_p = np.full((B, N), np.nan)
        for i in range(B):
            a_arr, ath_arr, asg_arr = d["a"][i], d["ath"][i], d["asg"][i]
            y0 = np.concatenate([[float(d["lneps"][i, 0])], h0_all[i]])

            def rhs(sv, y):
                a_v = np.interp(sv, s_half, a_arr)
                ath_v = np.interp(sv, s_half, ath_arr)
                asg_v = np.interp(sv, s_half, asg_arr)
                T = np.exp(0.25 * y[0])
                tauR = 5.0 * ETA_S_LL / T
                dle = -(4.0 / 3.0) * ath_v - 2.0 * asg_v * y[1]
                dh = a_v * dh_np(y[1:], asg_v / a_v, tauR)
                return np.concatenate(([dle], dh))

            sol = solve_ivp(rhs, (s_grid[0], s_grid[-1]), y0, t_eval=s_grid, method="BDF", rtol=1e-6, atol=1e-9)
            if sol.success and sol.y.shape[1] == N:
                le_p[i] = sol.y[0]
                chi_p[i] = sol.y[1]
        chi, le = np.asarray(d["chi"]), np.asarray(d["lneps"])
        div = (~np.isfinite(chi_p).all(1)) | (~np.isfinite(le_p).all(1)) | (np.abs(np.nan_to_num(chi_p, nan=9.0)) > 2.0).any(1)
        good = ~div
        if good.any():
            cg = chi_p[good]
            exc = np.maximum(np.maximum(0.0, -0.25 - cg.min(1)), np.maximum(0.0, cg.max(1) - 0.5))
            bviol, max_exc = float((exc > TOL).mean()), float(exc.max())
            rmse_chi = float(np.sqrt(np.mean((chi_p[good] - chi[good])**2)))
            rmse_le = float(np.sqrt(np.mean((le_p[good] - le[good])**2)))
        else:
            bviol, max_exc, rmse_chi, rmse_le = 1.0, float("nan"), float("nan"), float("nan")
        out[sp] = dict(rmse_chi=rmse_chi, rmse_lneps=rmse_le, frac_diverged=float(div.mean()),
                       frac_bound_viol=bviol, max_bound_exc=max_exc)
    return out


def eval_model_on_splits(model, params, ds, splits=("test_bjorken", "test_gubser", "test_synthetic")):
    out = {}
    TOL = 1e-6
    for sp in splits:
        if sp not in ds:
            continue
        b = {k: jnp.asarray(ds[sp][k], dtype=jnp.float64) for k in ("chi", "lneps", "a", "ath", "asg", "g0", "mw0") if k in ds[sp]}
        chi_p, le_p = map(np.asarray, simulate(model, params, b, ETA_S_LL))
        chi, le = np.asarray(b["chi"]), np.asarray(b["lneps"])
        div = (~np.isfinite(chi_p).all(1)) | (~np.isfinite(le_p).all(1)) | (np.abs(np.nan_to_num(chi_p, nan=9.0)) > 2.0).any(1)
        good = ~div
        if good.any():
            cg = chi_p[good]
            exc = np.maximum(np.maximum(0.0, -0.25 - cg.min(1)), np.maximum(0.0, cg.max(1) - 0.5))
            bviol, max_exc = float((exc > TOL).mean()), float(exc.max())
            rmse_chi = float(np.sqrt(np.mean((chi_p[good] - chi[good])**2)))
            rmse_le = float(np.sqrt(np.mean((le_p[good] - le[good])**2)))
        else:
            bviol, max_exc, rmse_chi, rmse_le = 1.0, float("nan"), float("nan"), float("nan")
        out[sp] = dict(rmse_chi=rmse_chi, rmse_lneps=rmse_le, frac_diverged=float(div.mean()),
                       frac_bound_viol=bviol, max_bound_exc=max_exc)
    return out


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    t0 = time.time()
    print("=== Major #7a: Leading-Log Second-Order Hydro (LL-DNMR & LL-BRSSS) ===", flush=True)
    tc_40_c1 = extract_ll_transport_coeffs(40, 16, 30.0, chem=1.0)
    tc_40_c0 = extract_ll_transport_coeffs(40, 16, 30.0, chem=0.0)
    tc_56_c1 = extract_ll_transport_coeffs(56, 24, 40.0, chem=1.0)

    m_dnmr_ll = build_ll_hydro("LL-DNMR", tc_40_c1["eta_s"], tc_40_c1["R_pi"], tc_40_c1["tau_pipi_over_taupi"])
    m_brsss_ll = build_ll_hydro("LL-BRSSS", tc_40_c1["eta_s"], tc_40_c1["R_pi"], tc_40_c1["tau_pipi_over_taupi"])

    ds_ll = load_all("results/dataset_llqcd.npz")
    ds_nonrs = load_all("results/dataset_llqcd_nonrs.npz")
    ds_c05 = load_all("results/dataset_llqcd_chem0.5.npz")
    ds_c2 = load_all("results/dataset_llqcd_chem2.npz")
    ds_st = load_all("results/dataset_llqcd_static.npz")

    hydro_eval = {}
    for m_h in (m_dnmr_ll, m_brsss_ll):
        ev_main = eval_model_on_splits(m_h, {}, ds_ll)
        ev_nonrs = eval_model_on_splits(m_h, {}, ds_nonrs, splits=tuple(ds_nonrs.keys()))
        ev_c05 = eval_model_on_splits(m_h, {}, ds_c05)
        ev_c2 = eval_model_on_splits(m_h, {}, ds_c2)
        ev_st = eval_model_on_splits(m_h, {}, ds_st, splits=("test_static",))
        hydro_eval[m_h.name] = dict(main=ev_main, nonrs=ev_nonrs, chem05=ev_c05, chem2=ev_c2, static=ev_st)
        print(f"  [{m_h.name:8s} main ] Bj={ev_main['test_bjorken']['rmse_chi']*1e3:.2f} (div={100*ev_main['test_bjorken']['frac_diverged']:.0f}%, bv={100*ev_main['test_bjorken']['frac_bound_viol']:.0f}%) | "
              f"Gub={ev_main['test_gubser']['rmse_chi']*1e3:.2f} (div={100*ev_main['test_gubser']['frac_diverged']:.0f}%, bv={100*ev_main['test_gubser']['frac_bound_viol']:.0f}%) | "
              f"Rnd={ev_main['test_synthetic']['rmse_chi']*1e3:.2f} (div={100*ev_main['test_synthetic']['frac_diverged']:.0f}%, bv={100*ev_main['test_synthetic']['frac_bound_viol']:.0f}%) | "
              f"Stat={ev_st['test_static']['rmse_chi']*1e3:.2f}", flush=True)

    print("\n=== Major #7b: Exact Multi-Weight Galerkin Projection (MW-Galerkin) ===", flush=True)
    Lq = make_solver(40, 16, 30.0, chem=1.0)
    m_gal, p_gal, gal_info = build_mw_galerkin(Lq, use_cont_gram=True)
    _, _, gal_info_disc = build_mw_galerkin(Lq, use_cont_gram=False)
    _, _, gal_info_56 = build_mw_galerkin(make_solver(56, 24, 40.0, chem=1.0), use_cont_gram=True)
    print(f"  [MW-Galerkin cont G] eta/s={gal_info['eta_s']:.5f}, ratio={gal_info['ratio']:.4f}, "
          f"gamma0={gal_info['gamma0_dimless']:.4f}, lam_min={gal_info['lam_min_active']:.4f}, "
          f"win_err=(S:{gal_info['err_short']:.4f}, M:{gal_info['err_mid']:.4f}, L:{gal_info['err_long']:.4f})", flush=True)
    print(f"  [MW-Galerkin disc G] eta/s={gal_info_disc['eta_s']:.5f}, ratio={gal_info_disc['ratio']:.4f}, gamma0={gal_info_disc['gamma0_dimless']:.4f}", flush=True)
    print(f"  [MW-Galerkin 56x24 ] eta/s={gal_info_56['eta_s']:.5f}, ratio={gal_info_56['ratio']:.4f}, gamma0={gal_info_56['gamma0_dimless']:.4f}", flush=True)
    print(f"  [MW-Galerkin modes ] {gal_info['modes']}", flush=True)

    print(f"  [MW-Galerkin eigs  ] { {k: [round(x, 2) for x in v] for k, v in gal_info['block_eigs'].items()} }", flush=True)
    # Use stiff-safe implicit BDF for MW-Galerkin (explicit RK4 at ds=0.04 overflows due to stiff high-l eigenvalues!)
    gal_eval_rk4 = eval_model_on_splits(m_gal, p_gal, ds_ll)
    gal_eval_main = eval_ode_bdf(m_gal, p_gal, ds_ll)
    gal_eval_nonrs = eval_ode_bdf(m_gal, p_gal, ds_nonrs, splits=tuple(ds_nonrs.keys()))
    gal_eval_st = eval_ode_bdf(m_gal, p_gal, ds_st, splits=("test_static",))
    m_gal05, p_gal05, _ = build_mw_galerkin(make_solver(40, 16, 30.0, chem=0.5), use_cont_gram=True)
    m_gal2, p_gal2, _ = build_mw_galerkin(make_solver(40, 16, 30.0, chem=2.0), use_cont_gram=True)
    gal_eval_c05 = eval_ode_bdf(m_gal05, p_gal05, ds_c05)
    gal_eval_c2 = eval_ode_bdf(m_gal2, p_gal2, ds_c2)
    print(f"  [MW-Galerkin RK4   ] div: Bj={100*gal_eval_rk4['test_bjorken']['frac_diverged']:.0f}%, Gub={100*gal_eval_rk4['test_gubser']['frac_diverged']:.0f}%, Rnd={100*gal_eval_rk4['test_synthetic']['frac_diverged']:.0f}%", flush=True)
    print(f"  [MW-Galerkin BDF   ] Bj={gal_eval_main['test_bjorken']['rmse_chi']*1e3:.2f} (div={100*gal_eval_main['test_bjorken']['frac_diverged']:.0f}%, bv={100*gal_eval_main['test_bjorken']['frac_bound_viol']:.0f}%) | "
          f"Gub={gal_eval_main['test_gubser']['rmse_chi']*1e3:.2f} (div={100*gal_eval_main['test_gubser']['frac_diverged']:.0f}%, bv={100*gal_eval_main['test_gubser']['frac_bound_viol']:.0f}%) | "
          f"Rnd={gal_eval_main['test_synthetic']['rmse_chi']*1e3:.2f} (div={100*gal_eval_main['test_synthetic']['frac_diverged']:.0f}%, bv={100*gal_eval_main['test_synthetic']['frac_bound_viol']:.0f}%) | "
          f"Stat={gal_eval_st['test_static']['rmse_chi']*1e3:.2f}", flush=True)
    for k, v in gal_eval_nonrs.items():
        print(f"  [MW-Galerkin nonRS ] {k}: RMSE_chi={v['rmse_chi']*1e3:.2f} (div={100*v['frac_diverged']:.0f}%, bv={100*v['frac_bound_viol']:.0f}%)", flush=True)

    out = dict(
        major7a_transport_coeffs=dict(g40_c1=tc_40_c1, g40_c0=tc_40_c0, g56_c1=tc_56_c1),
        major7a_hydro_eval=hydro_eval,
        major7b_galerkin_info=gal_info,
        major7b_galerkin_info_discG=gal_info_disc,
        major7b_galerkin_info_56x24=gal_info_56,
        major7b_galerkin_eval=dict(rk4=gal_eval_rk4, main_bdf=gal_eval_main, nonrs_bdf=gal_eval_nonrs,
                                   static_bdf=gal_eval_st, chem05_bdf=gal_eval_c05, chem2_bdf=gal_eval_c2),
    )
    with open("results/npb_audit_part3ab.json", "w") as f:
        json.dump(out, f, indent=1)
    # Also save Galerkin params so Part 3c can load them directly
    with open("results/mw_galerkin_params.pkl", "wb") as f:
        pickle.dump({k: np.asarray(v) for k, v in p_gal.items()}, f)
    print(f"\nSaved results/npb_audit_part3ab.json ({time.time()-t0:.1f}s)", flush=True)
