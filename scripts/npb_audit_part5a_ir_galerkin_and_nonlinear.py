"""NPB Report #3 Audit Part 5a:
  - Major #1: IR-cutoff q_min in {0.20, 0.10, 0.05, 0.02} sensitivity of discrete LLQCD and
              Galerkin projections on k={2,3,4,5} (singular) vs IR-regular k={3,4,5} and k={3,4,5,6};
              nonlinear transfer benchmark of IR-regular MW-Galerkin (k=3,4,5) under RK4 and BDF.
  - Major #3: Stronger nonlinear physical baselines:
              (a) Zero-parameter Bose-occupancy-rescaled nonlinear Galerkin (MW-Galerkin-Occ),
                  scaling K_l^Gal by exact I_a[e^{r_2} f_BE] / I_a^eq = 0.7308 e^{r_2} + 0.2692 e^{2 r_2};
              (b) Galerkin-locked equilibrium + learned chemistry modulation (MWGPCK-GalLock on IR-regular
                  k=3,4,5), preserving exact equilibrium eta/s=0.199 and tau_pi T/(eta/s)=6.33 by construction
                  while learning only K_0 and SO(3)-invariant chemistry gates D_l(r).
  - Minor #16: Wall-clock runtime comparison (LLQCD BDF PDE solver vs learned ODE inference).
"""
import json
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import pickle
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from numpy.polynomial import legendre as L
from scipy.integrate import solve_ivp
from scipy.linalg import cholesky, eig, eigh
from scipy.special import zeta

from lnnqgp.data import load_all, _grid
from lnnqgp.data_llqcd import ETA_S_LL, XI_COLL, make_solver
from lnnqgp.flows import bjorken, gubser
from lnnqgp.llqcd import LLQCD
from lnnqgp.multiweight import be_gram, be_gram_chem, kin_matrix, rs_table

os.chdir(os.path.join(os.path.dirname(__file__), ".."))

DS = 0.04
C1_BO = float(2.0 * zeta(3) / (np.pi**2 / 3.0))   # 0.730762969494...
C2_BO = 1.0 - C1_BO                               # 0.269237030505...


def linearise_llqcd_harmonic(Lq, ell):
    """Exact discrete linearisation of Lq.collision (+ chemistry if ell==0) in harmonic ell."""
    fbe = 1.0 / np.expm1(Lq.q)
    fbe2d = np.broadcast_to(fbe[:, None], (Lq.nq, Lq.nu)).copy()
    Pl = L.legval(Lq.u, np.eye(ell + 1)[ell])
    Pl_norm = float(np.sum(Lq.wu * Pl**2))
    eps_fd = 1e-7
    M_op = np.zeros((Lq.nq, Lq.nq), dtype=np.float64)
    for j in range(Lq.nq):
        df = np.zeros((Lq.nq, Lq.nu), dtype=np.float64)
        df[j, :] = fbe[j] * (1.0 + fbe[j]) * Pl
        Cp, _, _ = Lq.collision(fbe2d + eps_fd * df)
        Cm, _, _ = Lq.collision(fbe2d - eps_fd * df)
        if ell == 0 and Lq.chem:
            Cp = Cp + Lq.chemistry(fbe2d + eps_fd * df)
            Cm = Cm + Lq.chemistry(fbe2d - eps_fd * df)
        M_op[:, j] = (((Cp - Cm) / (2.0 * eps_fd)) @ (Lq.wu * Pl) / Pl_norm) / (fbe * (1.0 + fbe))
    return M_op


def galerkin_blocks_for_weights(Lq, weights, use_continuum_gram=True):
    """Build exact discrete Galerkin collision blocks K_l^Gal (l=0,2,4,6) for given radial weights."""
    fbe = 1.0 / np.expm1(Lq.q)
    fbe2d = np.broadcast_to(fbe[:, None], (Lq.nq, Lq.nu)).copy()
    w_rad = Lq.V * fbe * (1.0 + fbe)
    eps_eq, _, _, _ = Lq.moments(fbe2d, 1.0)
    T_eq = float(eps_eq**0.25)
    tauR = 5.0 * ETA_S_LL / T_eq

    # Discrete test functions phi_k(q) = q^{k-2} / (10 * sum(q^{k-2} V fbe))
    phis = np.stack([Lq.q**(k - 2) / (10.0 * np.sum((Lq.q**(k - 2)) * Lq.V * fbe)) for k in weights], axis=0)
    G_d = (phis * w_rad[None, :]) @ phis.T
    G_d = 0.5 * (G_d + G_d.T)
    G_c, Gh_c, Gih_c, _ = be_gram(weights)
    G0_c, G0h_c, G0ih_c = be_gram_chem(weights)

    j3 = weights.index(3)
    oth = [i for i in range(len(weights)) if i != j3]
    G_use = G_c if use_continuum_gram else G_d
    ev_G, V_G = eigh(G_use)
    Gh = (V_G * np.sqrt(ev_G)) @ V_G.T
    Gih = (V_G / np.sqrt(ev_G)) @ V_G.T

    blocks = {}
    evals_out = {}
    for ell in (0, 2, 4, 6):
        L_op = linearise_llqcd_harmonic(Lq, ell)
        M_d = (phis * w_rad[None, :]) @ (-L_op @ phis.T)
        M_d = 0.5 * (M_d + M_d.T)
        if ell == 0:
            # Project onto orthogonal complement of energy (j3) using Schur complement
            G_oo = G_d[np.ix_(oth, oth)]
            G_o3 = G_d[oth, j3:j3 + 1]
            G0_d = 0.5 * ((G_oo - G_o3 @ G_o3.T / G_d[j3, j3]) + (G_oo - G_o3 @ G_o3.T / G_d[j3, j3]).T)
            # Energy-projected test functions psi_i = phi_i - (G_{i3}/G_{33}) phi_3
            P_orth = np.eye(len(weights))[oth, :] - (G_o3 / G_d[j3, j3]) @ np.eye(len(weights))[j3:j3 + 1, :]
            M0_d = P_orth @ M_d @ P_orth.T
            M0_d = 0.5 * (M0_d + M0_d.T)
            G0_u = G0_c if use_continuum_gram else G0_d
            ev0, V0 = eigh(G0_u)
            G0h = (V0 * np.sqrt(ev0)) @ V0.T
            G0ih = (V0 / np.sqrt(ev0)) @ V0.T
            S0 = G0ih @ (tauR * M0_d) @ G0ih
            S0 = 0.5 * (S0 + S0.T)
            e0_v, U0 = eigh(S0)
            e0_v = np.maximum(e0_v, 0.0)
            S0_psd = (U0 * e0_v) @ U0.T
            # Lower-triangular Cholesky factor L0 such that L0 L0^T = S0_psd
            L0 = cholesky(S0_psd + 1e-12 * np.eye(len(oth)), lower=True)
            blocks[0] = dict(K=G0h @ S0_psd @ G0ih, S=S0_psd, L=L0)
            evals_out[0] = e0_v.tolist()
        else:
            S_l = Gih @ (tauR * M_d) @ Gih
            S_l = 0.5 * (S_l + S_l.T)
            el_v, Ul = eigh(S_l)
            el_v = np.maximum(el_v, 0.0)
            S_psd = (Ul * el_v) @ Ul.T
            Ll = cholesky(S_psd + 1e-12 * np.eye(len(weights)), lower=True)
            blocks[ell] = dict(K=Gh @ S_psd @ Gih, S=S_psd, L=Ll)
            evals_out[ell] = el_v.tolist()

    # Compute Kubo response in l=2
    a3 = 1.0 / (10.0 * np.sum(Lq.q * Lq.V * fbe)) if not use_continuum_gram else (1.0 / (10.0 * 6.0 * zeta(4)))
    c2 = -G_use[:, j3] / a3
    K2 = blocks[2]["K"]
    e3 = np.zeros(len(weights)); e3[j3] = 1.0
    v1 = np.linalg.solve(K2, c2)
    v2 = np.linalg.solve(K2, v1)
    I0 = tauR * float(e3 @ v1)
    I1 = (tauR**2) * float(e3 @ v2)
    eta_g = -(T_eq / 2.0) * I0
    rat_g = (I1 / I0) * T_eq / eta_g
    gamma0_g = float((e3 @ (K2 @ c2)) / (e3 @ c2))
    return blocks, evals_out, dict(eta_s=eta_g, ratio=rat_g, gamma0=gamma0_g, T_eq=T_eq)


def eval_mw_ode_numpy(weights, K_blocks, ds_dict, method="BDF", occ_scale=False, rk4_substeps=1,
                      splits=("test_bjorken", "test_gubser", "test_synthetic")):
    """Pure-NumPy ODE integrator for arbitrary multi-weight Gram-PSD blocks (BDF or explicit RK4),
    with optional zero-parameter Bose-occupancy scaling Phi_occ(r_2) = C1 e^{r_2} + C2 e^{2 r_2}."""
    ws = tuple(weights)
    n_ang = 3
    others = [k for k in ws if k != 3]
    blocks = [(3, 0, False)]
    idx = n_ang
    for k in others:
        blocks.append((k, idx, True))
        idx += 1 + n_ang
    N_dim = idx
    MW_STORED = (2, 3, 4, 5)
    Ms = {k: kin_matrix(k, n_ang + 2) for k in ws}
    tabs = {k: rs_table(k) for k in ws}
    kin = {k: (Ms[k][1:n_ang + 1, 0] / 10.0, Ms[k][1:n_ang + 1, 1:n_ang + 1], Ms[k][n_ang, n_ang + 1], Ms[k][0, 1]) for k in ws}

    # Assemble full K_full (N_dim x N_dim)
    pos = {}
    for k, st, hr in blocks:
        a = st + (1 if hr else 0)
        if hr:
            pos[(k, 0)] = st
        for j in range(n_ang):
            pos[(k, 2 * (j + 1))] = a + j
    groups = {l: [pos[(k, l)] for k in ws if (k, l) in pos] for l in (0, 2, 4, 6)}
    K_ang = np.zeros((N_dim, N_dim), dtype=np.float64)
    K_ch = np.zeros((N_dim, N_dim), dtype=np.float64)
    for l in (2, 4, 6):
        ix = groups[l]
        K_ang[np.ix_(ix, ix)] = K_blocks[l]["K"]
    if 0 in K_blocks and len(groups[0]) > 0:
        ix0 = groups[0]
        K_ch[np.ix_(ix0, ix0)] = K_blocks[0]["K"]
    r2_idx = pos.get((2, 0), None)
    r4_idx = pos.get((4, 0), None)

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
        if occ_scale:
            # Physically, I_a[e^r f_BE]/I_a^eq = C1 e^r + C2 e^{2r}; use r_2 if present, else -r_4 proxy
            r_eff = np.clip(h[r2_idx] if r2_idx is not None else (-h[r4_idx]), -4.0, 2.0)
            phi = C1_BO * np.exp(r_eff) + C2_BO * np.exp(2.0 * r_eff)
            coll = phi * (K_ang @ h) + (K_ch @ h)
        else:
            coll = (K_ang + K_ch) @ h
        return sig * fs - coll / tauR

    out = {}
    for sp in splits:
        if sp not in ds_dict:
            continue
        d = ds_dict[sp]
        B, Nt = d["chi"].shape
        s_grid = DS * np.arange(Nt)
        s_half = 0.5 * DS * np.arange(2 * Nt - 1)
        mw0 = np.asarray(d["mw0"], dtype=np.float64)
        # Extract initial state h0 matching weights
        h0_parts = [mw0[:, MW_STORED.index(3), 1:1 + n_ang]]
        for k in others:
            h0_parts.append(mw0[:, MW_STORED.index(k), :1 + n_ang])
        h0_all = np.concatenate(h0_parts, axis=1)
        chi_p = np.full((B, Nt), np.nan)
        le_p = np.full((B, Nt), np.nan)

        for i in range(B):
            a_arr, ath_arr, asg_arr = d["a"][i], d["ath"][i], d["asg"][i]
            y0 = np.concatenate([[float(d["lneps"][i, 0])], h0_all[i]])
            if method == "BDF":
                def rhs(sv, y):
                    a_v = np.interp(sv, s_half, a_arr)
                    ath_v = np.interp(sv, s_half, ath_arr)
                    asg_v = np.interp(sv, s_half, asg_arr)
                    T = np.exp(0.25 * np.clip(y[0], -20.0, 20.0))
                    tauR = 5.0 * ETA_S_LL / T
                    dle = -(4.0 / 3.0) * ath_v - 2.0 * asg_v * y[1]
                    dh = a_v * dh_np(y[1:], asg_v / a_v, tauR)
                    return np.concatenate(([dle], dh))
                sol = solve_ivp(rhs, (s_grid[0], s_grid[-1]), y0, t_eval=s_grid, method="BDF", rtol=1e-6, atol=1e-9)
                if sol.success and sol.y.shape[1] == Nt:
                    le_p[i] = sol.y[0]
                    chi_p[i] = sol.y[1]
            else:
                # Explicit RK4 with rk4_substeps per DS=0.04 interval
                y = y0.copy()
                le_p[i, 0], chi_p[i, 0] = y[0], y[1]
                h_step = DS / rk4_substeps
                ok_i = True
                for k in range(Nt - 1):
                    s_base = s_grid[k]
                    for sub in range(rk4_substeps):
                        sv0 = s_base + sub * h_step
                        svh = sv0 + 0.5 * h_step
                        sv1 = sv0 + h_step
                        def f_rk(sv, yy):
                            a_v = np.interp(sv, s_half, a_arr)
                            ath_v = np.interp(sv, s_half, ath_arr)
                            asg_v = np.interp(sv, s_half, asg_arr)
                            T = np.exp(0.25 * np.clip(yy[0], -20.0, 20.0))
                            tauR = 5.0 * ETA_S_LL / T
                            dle = -(4.0 / 3.0) * ath_v - 2.0 * asg_v * yy[1]
                            dh = a_v * dh_np(yy[1:], asg_v / a_v, tauR)
                            return np.concatenate(([dle], dh))
                        k1 = f_rk(sv0, y)
                        k2 = f_rk(svh, y + 0.5 * h_step * k1)
                        k3 = f_rk(svh, y + 0.5 * h_step * k2)
                        k4 = f_rk(sv1, y + h_step * k3)
                        y = y + (h_step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
                        if not np.all(np.isfinite(y)) or abs(y[1]) > 5.0:
                            ok_i = False
                            break
                    if not ok_i:
                        break
                    le_p[i, k + 1], chi_p[i, k + 1] = y[0], y[1]
        chi = np.asarray(d["chi"])
        div = (~np.isfinite(chi_p).all(1)) | (np.abs(np.nan_to_num(chi_p, nan=9.0)) > 2.0).any(1)
        good = ~div
        if good.any():
            cg = chi_p[good]
            exc = np.maximum(np.maximum(0.0, -0.25 - cg.min(1)), np.maximum(0.0, cg.max(1) - 0.5))
            bv = float((exc > 1e-6).mean())
            rmse = float(np.sqrt(np.mean((cg - chi[good])**2)))
        else:
            bv, rmse = 1.0, float("nan")
        out[sp] = dict(rmse_chi=rmse, frac_div=float(div.mean()), frac_bv=bv)
    return out


def train_galerkin_locked_and_ir_regular(sets_llqcd, sets_elastic, gal345_blocks, gal345_el_blocks):
    """Train on IR-regular k=(3,4,5) basis:
       1. MWGPCK-GalLock (k=3,4,5): K_2, K_4, K_6 frozen at exact linearised Galerkin projection!
          Learns ONLY K_0 and SO(3)-invariant mode chemistry gates Vg_l (21 params), preserving
          exact equilibrium eta/s = 0.199 and tau_pi T/(eta/s) = 6.33 by construction!
       2. MWGPMK (k=3,4,5): fully learned Gram-PSD + mode chemistry on the exact same IR-regular basis.
       Uses RK4 with 2 substeps (ds=0.02) so IR-regular Galerkin l=6 (lambda_max~50) stays inside RK4 stability."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import optax
    from lnnqgp.models import build, simulate

    def simulate_substep(model, params, batch, eta_s, substeps=2):
        # RK4 integration with `substeps` substeps per DS=0.04 grid interval (linearly interpolated rates)
        a_full, ath_full, asg_full = batch["a"], batch["ath"], batch["asg"]
        B, N = batch["chi"].shape
        x0 = batch["mw0"] if model.use_mw else (batch["g0"] if model.use_g0 else batch["chi"][:, 0])
        h0 = model.init_state(params, x0)
        le0 = batch["lneps"][:, 0]
        h_dt = DS / substeps

        def step_interval(carry, k_idx):
            h, le = carry
            # Rates at endpoints and midpoint of interval [k, k+1]
            a0, a_m, a1 = a_full[:, 2*k_idx], a_full[:, 2*k_idx + 1], a_full[:, 2*k_idx + 2]
            t0, t_m, t1 = ath_full[:, 2*k_idx], ath_full[:, 2*k_idx + 1], ath_full[:, 2*k_idx + 2]
            s0, s_m, s1 = asg_full[:, 2*k_idx], asg_full[:, 2*k_idx + 1], asg_full[:, 2*k_idx + 2]

            def rate_at(u):
                # Quadratic Lagrange interpolation over u in [0, 1] using (0, 0.5, 1)
                w0 = (1.0 - u) * (1.0 - 2.0 * u)
                wm = 4.0 * u * (1.0 - u)
                w1 = u * (2.0 * u - 1.0)
                return w0*a0 + wm*a_m + w1*a1, w0*t0 + wm*t_m + w1*t1, w0*s0 + wm*s_m + w1*s1

            def f_rhs(hh, ll, aa, att, ass):
                T = jnp.exp(0.25 * jnp.clip(ll, -20.0, 20.0))
                tauR = 5.0 * eta_s / T
                dle = -(4.0 / 3.0) * att - 2.0 * ass * hh[:, 0]
                dh = aa[:, None] * model.dh(params, hh, ass / aa, att / aa, tauR)
                return dh, dle

            def one_sub(c_sub, sub_i):
                hh, ll = c_sub
                u0 = sub_i / substeps
                um = (sub_i + 0.5) / substeps
                u1 = (sub_i + 1.0) / substeps
                aa0, tt0, ss0 = rate_at(u0)
                aam, ttm, ssm = rate_at(um)
                aa1, tt1, ss1 = rate_at(u1)
                k1h, k1l = f_rhs(hh, ll, aa0, tt0, ss0)
                k2h, k2l = f_rhs(hh + 0.5*h_dt*k1h, ll + 0.5*h_dt*k1l, aam, ttm, ssm)
                k3h, k3l = f_rhs(hh + 0.5*h_dt*k2h, ll + 0.5*h_dt*k2l, aam, ttm, ssm)
                k4h, k4l = f_rhs(hh + h_dt*k3h, ll + h_dt*k3l, aa1, tt1, ss1)
                hn = hh + (h_dt / 6.0) * (k1h + 2.0*k2h + 2.0*k3h + k4h)
                ln = ll + (h_dt / 6.0) * (k1l + 2.0*k2l + 2.0*k3l + k4l)
                return (hn, ln), None

            (hn, ln), _ = jax.lax.scan(one_sub, (h, le), jnp.arange(substeps))
            return (hn, ln), (hn[:, 0], ln)

        _, (chis, les) = jax.lax.scan(step_interval, (h0, le0), jnp.arange(N - 1))
        return jnp.concatenate([h0[:, :1], chis.T], 1), jnp.concatenate([le0[:, None], les.T], 1)

    res = {}
    for ds_name, sets, g_blocks in [("llqcd", sets_llqcd, gal345_blocks), ("elastic", sets_elastic, gal345_el_blocks)]:
        tr = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in sets["train"].items()}
        va = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in sets["val"].items()}
        m_ir = build("KLTC-MWGPMK:w345:a3", 11)

        for mode_label, freeze_angular in [("MWGPMK-GalLock(k=345)", True), ("MWGPMK-learned(k=345)", False)]:
            bj_l, gb_l, rn_l, eta_l, rat_l = [], [], [], [], []
            for s_idx in range(3):
                p0 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), m_ir.init(jax.random.PRNGKey(s_idx)))
                if freeze_angular:
                    for ell in (2, 4, 6):
                        p0[f"L{ell}"] = jnp.asarray(g_blocks[ell]["L"], dtype=jnp.float64)
                    if 0 in g_blocks:
                        p0["L0"] = jnp.asarray(g_blocks[0]["L"], dtype=jnp.float64)
                    frozen_keys = {"L2", "L4", "L6"}
                    trainable = {k: v for k, v in p0.items() if k not in frozen_keys}
                    fixed = {k: v for k, v in p0.items() if k in frozen_keys}
                else:
                    trainable = p0
                    fixed = {}

                def merge(tp):
                    return {**fixed, **tp}

                def loss_fn(tp, b):
                    cp, lp = simulate_substep(m_ir, merge(tp), b, ETA_S_LL, substeps=4 if freeze_angular else 2)
                    return jnp.mean((cp - b["chi"])**2) / 0.01 + jnp.mean((lp - b["lneps"])**2) * 0.1

                epochs = 2000
                sched = optax.cosine_decay_schedule(3e-3, epochs, alpha=0.02)
                opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
                st = opt.init(trainable)

                @jax.jit
                def step(tp, state, b):
                    l, g = jax.value_and_grad(loss_fn)(tp, b)
                    ok = jnp.isfinite(l) & jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(g)]))
                    g = jax.tree_util.tree_map(lambda x: jnp.where(ok, x, 0.0), g)
                    upd, st2 = opt.update(g, state, tp)
                    return optax.apply_updates(tp, upd), st2

                val_fn = jax.jit(loss_fn)
                rng = np.random.default_rng(s_idx)
                ntr = tr["chi"].shape[0]
                bs = min(32, ntr)
                best, best_tp = float("inf"), trainable
                for ep in range(epochs):
                    idx = rng.choice(ntr, bs, replace=False)
                    trainable, st = step(trainable, st, {k: v[idx] for k, v in tr.items()})
                    if ep % 50 == 0 or ep == epochs - 1:
                        vl = float(val_fn(trainable, va))
                        if np.isfinite(vl) and vl < best:
                            best, best_tp = vl, trainable
                full_p = merge(best_tp)
                # Evaluate with 4 substeps on all test splits
                evs = {}
                for sp in ("test_bjorken", "test_gubser", "test_synthetic"):
                    b = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in sets[sp].items()}
                    cp, _ = simulate_substep(m_ir, full_p, b, ETA_S_LL, substeps=4)
                    evs[sp] = float(np.sqrt(np.mean((np.asarray(cp) - np.asarray(b["chi"]))**2)))
                bj_l.append(evs["test_bjorken"]); gb_l.append(evs["test_gubser"]); rn_l.append(evs["test_synthetic"])
                # Equilibrium Kubo response
                K_eq = np.asarray(m_ir.kmat(full_p), dtype=np.float64)
                c_eq = np.asarray(m_ir.source(full_p), dtype=np.float64)
                l2_ix = [t[0] for t in m_ir.tmap if t[2] == 1]
                K2 = K_eq[np.ix_(l2_ix, l2_ix)]
                c2 = c_eq[l2_ix]
                e0 = np.zeros(len(l2_ix)); e0[0] = 1.0
                v1 = np.linalg.solve(K2, c2); v2 = np.linalg.solve(K2, v1)
                I0 = float(e0 @ v1); I1 = float(e0 @ v2)
                eta_l.append(float(-2.5 * ETA_S_LL * I0))
                rat_l.append(float(-2.0 * I1 / (I0**2)))

            key = f"{ds_name}|{mode_label}"
            res[key] = dict(
                n_trainable=int(sum(int(np.asarray(v).size) for v in jax.tree_util.tree_leaves(trainable))),
                bj=[float(np.mean(bj_l)), float(np.std(bj_l))],
                gub=[float(np.mean(gb_l)), float(np.std(gb_l))],
                rnd=[float(np.mean(rn_l)), float(np.std(rn_l))],
                eta_s=[float(np.mean(eta_l)), float(np.std(eta_l))],
                ratio=[float(np.mean(rat_l)), float(np.std(rat_l))],
            )
            r = res[key]
            print(
                f"  [{key:32s}] params={r['n_trainable']:2d} | Bj={r['bj'][0]*1e3:5.2f}({r['bj'][1]*1e3:.2f}) "
                f"Gub={r['gub'][0]*1e3:5.2f}({r['gub'][1]*1e3:.2f}) Rnd={r['rnd'][0]*1e3:5.2f}({r['rnd'][1]*1e3:.2f}) | "
                f"eta={r['eta_s'][0]:.3f}({r['eta_s'][1]:.3f}) rat={r['ratio'][0]:.2f}({r['ratio'][1]:.2f})",
                flush=True,
            )
    return res


def benchmark_runtimes(sets_llqcd):
    """Minor #16: Wall-clock runtime comparison between reference LLQCD PDE solver and learned ODEs."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from lnnqgp.models import build, simulate

    Lq = make_solver(40, 16, 30.0, chem=1.0)
    flow_g = gubser(-2.0, 2.0)
    s_g, _ = _grid(flow_g.s0, flow_g.s1)
    d_gub = sets_llqcd["test_gubser"]
    t_pde = []
    for i in range(5):
        t0 = time.perf_counter()
        Lq.solve(flow_g, float(d_gub["T0"][i]), float(d_gub["xi0"][i]), s_g, dense_jac=True, mw=False)
        t_pde.append(time.perf_counter() - t0)

    out = dict(pde_gubser_single_s=[float(np.mean(t_pde)), float(np.std(t_pde))])
    b_96 = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in d_gub.items()}
    b_1 = {k: v[:1] for k, v in b_96.items()}
    for tag, mname, n in [
        ("KLTC-C-sym-fixcW_n5", "KLTC-C-sym-fixcW", 5),
        ("MWGPCK_n15", "KLTC-MWGPCK:w2345:a3", 15),
    ]:
        m = build(mname, n)
        p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), m.init(jax.random.PRNGKey(0)))
        fn = jax.jit(lambda bb: simulate(m, p, bb, ETA_S_LL))
        # Warm up JIT
        _ = jax.block_until_ready(fn(b_1))
        _ = jax.block_until_ready(fn(b_96))
        t1s, t96s = [], []
        for _ in range(20):
            t0 = time.perf_counter(); jax.block_until_ready(fn(b_1)); t1s.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); jax.block_until_ready(fn(b_96)); t96s.append(time.perf_counter() - t0)
        out[tag] = dict(
            single_ms=[float(np.mean(t1s)*1e3), float(np.std(t1s)*1e3)],
            batch96_ms=[float(np.mean(t96s)*1e3), float(np.std(t96s)*1e3)],
            per_traj_in_batch96_ms=float(np.mean(t96s)*1e3 / 96.0),
            speedup_single=float(np.mean(t_pde) / np.mean(t1s)),
            speedup_batch96=float(np.mean(t_pde) / (np.mean(t96s) / 96.0)),
        )
        print(
            f"  [Runtime {tag:22s}] PDE={np.mean(t_pde):.2f}s/traj | ODE single={out[tag]['single_ms'][0]:.2f}ms "
            f"({out[tag]['speedup_single']:.0f}x) | batch96={out[tag]['batch96_ms'][0]:.2f}ms "
            f"({out[tag]['per_traj_in_batch96_ms']:.3f}ms/traj, {out[tag]['speedup_batch96']:.0f}x)",
            flush=True,
        )
    return out


if __name__ == "__main__":
    t_all = time.time()
    print("=== Part 5a: IR-Cutoff Sweep, IR-Regular Galerkin, Nonlinear Closures & Runtimes ===", flush=True)

    # 1. IR-cutoff sweep across qmin in {0.20, 0.10, 0.05, 0.02}
    ir_sweep = {}
    for qmin, nq in [(0.20, 40), (0.10, 52), (0.05, 64), (0.02, 80)]:
        Lq = LLQCD(nq=nq, nu=16, qmin=qmin, qmax=30.0, xi=XI_COLL, chem=1.0, eta_ref=ETA_S_LL)
        fbe = 1.0 / np.expm1(Lq.q)
        fbe2d = np.broadcast_to(fbe[:, None], (Lq.nq, Lq.nu)).copy()
        w_rad = Lq.V * fbe * (1.0 + fbe)
        eps_eq, _, _, _ = Lq.moments(fbe2d, 1.0)
        T_eq = float(eps_eq**0.25)
        tauR = 5.0 * ETA_S_LL / T_eq

        L2 = linearise_llqcd_harmonic(Lq, 2)
        sw = np.sqrt(w_rad)
        S2 = 0.5 * (sw[:, None] * (-L2) / sw[None, :] + (sw[:, None] * (-L2) / sw[None, :]).T)
        ev_f, U_f = eigh(S2)
        E_eq = np.sum(Lq.q * Lq.V * fbe)
        wts = (U_f.T @ (sw * Lq.q))**2 / (10.0 * E_eq)
        I0 = -np.sum(wts / ev_f); I1 = -np.sum(wts / ev_f**2)
        eta_f = -(T_eq / 2.0) * I0; rat_f = (I1 / I0) * T_eq / eta_f
        g0_f = tauR * float(np.sum(wts * ev_f) / np.sum(wts))

        entry = dict(
            qmin=qmin, nq=nq,
            full=dict(eta_s=float(eta_f), ratio=float(rat_f), gamma0=float(g0_f),
                      lam_min=float(ev_f[0]*tauR), lam_max=float(ev_f[-1]*tauR)),
            bases={},
        )
        for bname, ws in [("k2345", (2, 3, 4, 5)), ("k345", (3, 4, 5)), ("k3456", (3, 4, 5, 6))]:
            _, evs, kinfo = galerkin_blocks_for_weights(Lq, ws, use_continuum_gram=False)
            entry["bases"][bname] = dict(
                lmax_l2=float(max(evs[2])), lmax_l4=float(max(evs[4])), lmax_l6=float(max(evs[6])),
                lmin_l2=float(min(evs[2])),
                eta_s=kinfo["eta_s"], ratio=kinfo["ratio"], gamma0=kinfo["gamma0"],
            )
        ir_sweep[f"qmin_{qmin:.2f}"] = entry
        b2, b3, b4 = entry["bases"]["k2345"], entry["bases"]["k345"], entry["bases"]["k3456"]
        print(
            f"  qmin={qmin:.2f} (nq={nq}): full(rat={rat_f:.3f}, g0={g0_f:.3f}) | "
            f"k2345 lmax(l2,l4,l6)=({b2['lmax_l2']:.1f},{b2['lmax_l4']:.1f},{b2['lmax_l6']:.1f}) | "
            f"k345 lmax=({b3['lmax_l2']:.1f},{b3['lmax_l4']:.1f},{b3['lmax_l6']:.1f}) rat={b3['ratio']:.3f} | "
            f"k3456 lmax=({b4['lmax_l2']:.1f},{b4['lmax_l4']:.1f},{b4['lmax_l6']:.1f}) rat={b4['ratio']:.3f}",
            flush=True,
        )

    # 2. Evaluate IR-regular k=(3,4,5) Galerkin & zero-parameter occupancy-rescaled nonlinear Galerkin
    Lq_c1 = make_solver(40, 16, 30.0, chem=1.0)
    Lq_c0 = make_solver(40, 16, 30.0, chem=0.0)
    gal2345_c1, ev2345_c1, k2345_c1 = galerkin_blocks_for_weights(Lq_c1, (2, 3, 4, 5), use_continuum_gram=True)
    gal345_c1, ev345_c1, k345_c1 = galerkin_blocks_for_weights(Lq_c1, (3, 4, 5), use_continuum_gram=True)
    gal2345_c0, _, _ = galerkin_blocks_for_weights(Lq_c0, (2, 3, 4, 5), use_continuum_gram=True)
    gal345_c0, _, _ = galerkin_blocks_for_weights(Lq_c0, (3, 4, 5), use_continuum_gram=True)

    ds_llqcd = load_all("results/dataset_llqcd.npz")
    z_pos = np.load("results/dataset_llqcd_poschem.npz", allow_pickle=False)
    ds_pos = {sp: {k.split("/")[1]: z_pos[k] for k in z_pos.files if k.startswith(f"{sp}/")}
              for sp in ("train", "val", "test_bjorken", "test_gubser", "test_synthetic")}
    z_el = np.load("results/dataset_llqcd_elastic.npz", allow_pickle=False)
    ds_el = {sp: {k.split("/")[1]: z_el[k] for k in z_el.files if k.startswith(f"{sp}/")}
             for sp in ("train", "val", "test_bjorken", "test_gubser", "test_synthetic")}

    print("\n=== Evaluating IR-regular Galerkin (k=3,4,5) & Nonlinear Occupancy-Rescaled Galerkin ===", flush=True)
    gal_evals = {}
    for ds_label, ds_obj, gb2, gb3 in [
        ("llqcd", ds_llqcd, gal2345_c1, gal345_c1),
        ("poschem", ds_pos, gal2345_c1, gal345_c1),
        ("elastic", ds_el, gal2345_c0, gal345_c0),
    ]:
        for tag, ws, gbl, meth, occ, sub in [
            ("MW-Gal(k345, RK4 ds=0.04)", (3, 4, 5), gb3, "RK4", False, 1),
            ("MW-Gal(k345, RK4 ds=0.01)", (3, 4, 5), gb3, "RK4", False, 4),
            ("MW-Gal(k345, BDF)", (3, 4, 5), gb3, "BDF", False, 1),
            ("MW-Gal-Occ(k2345, BDF)", (2, 3, 4, 5), gb2, "BDF", True, 1),
            ("MW-Gal-Occ(k345, BDF)", (3, 4, 5), gb3, "BDF", True, 1),
        ]:
            ev = eval_mw_ode_numpy(ws, gbl, ds_obj, method=meth, occ_scale=occ, rk4_substeps=sub)
            gal_evals[f"{ds_label}|{tag}"] = ev
            print(
                f"  [{ds_label:7s} | {tag:26s}] Bj={ev['test_bjorken']['rmse_chi']*1e3:5.2f}(div={ev['test_bjorken']['frac_div']*100:4.0f}%) "
                f"Gub={ev['test_gubser']['rmse_chi']*1e3:5.2f}(div={ev['test_gubser']['frac_div']*100:4.0f}%) "
                f"Rnd={ev['test_synthetic']['rmse_chi']*1e3:5.2f}(div={ev['test_synthetic']['frac_div']*100:4.0f}%)",
                flush=True,
            )

    # 3. Train Galerkin-locked equilibrium + learned chemistry modulation on IR-regular k=(3,4,5)
    print("\n=== Training Galerkin-Locked Equilibrium + Learned Chemistry Modulation (k=3,4,5) ===", flush=True)
    gallock_res = train_galerkin_locked_and_ir_regular(ds_llqcd, ds_el, gal345_c1, gal345_c0)

    # 4. Wall-clock runtime comparison
    print("\n=== Wall-Clock Runtime Benchmark (Minor #16) ===", flush=True)
    rt_res = benchmark_runtimes(ds_llqcd)

    out = dict(
        ir_cutoff_sweep=ir_sweep,
        gal345_c1_info=dict(evals=ev345_c1, kubo=k345_c1),
        galerkin_and_occ_evals=gal_evals,
        gallock_and_ir_learned=gallock_res,
        runtimes=rt_res,
    )
    with open("results/npb_audit_part5a.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nSaved results/npb_audit_part5a.json ({time.time()-t_all:.1f}s)", flush=True)
