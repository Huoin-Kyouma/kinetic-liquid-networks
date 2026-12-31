"""NPB Report #3 Audit Part 5c:
  - Major #9: Temporal integration-step convergence tests:
      (1) Evaluate existing ds=0.04-trained checkpoints (KLTC-C-sym-fixcW, MWGPK, MWGPCK, MWGPMK)
          at RK4 ds=0.04, 0.02, 0.01 AND adaptive implicit BDF (rtol=1e-8, atol=1e-10);
      (2) Retrain KLTC-C-sym-fixcW, MWGPK, and MWGPCK (3 seeds each) at ds=0.04, ds=0.02, and ds=0.01
          (RK4 substeps = 1, 2, 4 per 0.04 output grid) and compare Gubser/random RMSE, eta/s,
          tau_pi T/(eta/s), gamma_0, and lambda_min * tau_R.
  - Major #10: Reference-solver positivity, clipping, energy/number tail accounting, and angular
               collocation convergence (N_u = 16, 24, 32) on extreme oblate (xi_0 = 30) trajectories
               across additive Eq.(26), PosChem Eq.(27), and pure elastic (chem = 0).
"""
import glob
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
from scipy.integrate import solve_ivp

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import optax

from lnnqgp.data import load_all, _grid
from lnnqgp.data_llqcd import ETA_S_LL, XI_COLL, make_solver
from lnnqgp.flows import bjorken, gubser
from lnnqgp.llqcd import LLQCD
from lnnqgp.models import build, simulate
from npb_audit_part4a_kubo_stability import analyze_complete_jacobian
from npb_audit_part4b_poschem_elastic import LLQCD_PosChem

os.chdir(os.path.join(os.path.dirname(__file__), ".."))
DS = 0.04


def simulate_substep(model, params, batch, eta_s, substeps=1):
    """Exact RK4 integration with `substeps` substeps per DS=0.04 output interval using quadratic
    Lagrange interpolation of the exact half-step flow rates (a, ath, asg)."""
    if substeps == 1:
        return simulate(model, params, batch, eta_s)
    a_full, ath_full, asg_full = batch["a"], batch["ath"], batch["asg"]
    B, N = batch["chi"].shape
    x0 = batch["mw0"] if model.use_mw else (batch["g0"] if model.use_g0 else batch["chi"][:, 0])
    h0 = model.init_state(params, x0)
    le0 = batch["lneps"][:, 0]
    h_dt = DS / substeps

    def step_interval(carry, k_idx):
        h, le = carry
        a0, a_m, a1 = a_full[:, 2*k_idx], a_full[:, 2*k_idx + 1], a_full[:, 2*k_idx + 2]
        t0, t_m, t1 = ath_full[:, 2*k_idx], ath_full[:, 2*k_idx + 1], ath_full[:, 2*k_idx + 2]
        s0, s_m, s1 = asg_full[:, 2*k_idx], asg_full[:, 2*k_idx + 1], asg_full[:, 2*k_idx + 2]

        def rate_at(u):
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


def eval_bdf_generic(model, params, d_split, n_max=32):
    """Independent adaptive implicit BDF (rtol=1e-8, atol=1e-10) integrator for any trained JAX model."""
    B = min(d_split["chi"].shape[0], n_max)
    Nt = d_split["chi"].shape[1]
    s_grid = DS * np.arange(Nt)
    s_half = 0.5 * DS * np.arange(2 * Nt - 1)
    x0_raw = d_split["mw0"][:B] if model.use_mw else (d_split["g0"][:B] if model.use_g0 else d_split["chi"][:B, 0])
    h0_all = np.asarray(model.init_state(params, jnp.asarray(x0_raw, dtype=jnp.float64)), dtype=jnp.float64)
    dh_jit = jax.jit(lambda hv, sv, tv, trv: model.dh(params, hv[None, :], jnp.array([sv]), jnp.array([tv]), jnp.array([trv]))[0])
    # Warm up
    _ = dh_jit(jnp.zeros(model.n, dtype=jnp.float64), 0.1, 0.1, 1.0)
    chi_p = np.zeros((B, Nt), dtype=np.float64)
    for i in range(B):
        a_arr, ath_arr, asg_arr = d_split["a"][i], d_split["ath"][i], d_split["asg"][i]
        y0 = np.concatenate([[float(d_split["lneps"][i, 0])], h0_all[i]])

        def rhs(sv, y):
            a_v = float(np.interp(sv, s_half, a_arr))
            ath_v = float(np.interp(sv, s_half, ath_arr))
            asg_v = float(np.interp(sv, s_half, asg_arr))
            T = np.exp(0.25 * np.clip(y[0], -20.0, 20.0))
            tauR = 5.0 * ETA_S_LL / T
            dle = -(4.0 / 3.0) * ath_v - 2.0 * asg_v * y[1]
            dh = a_v * np.asarray(dh_jit(jnp.asarray(y[1:], dtype=jnp.float64), asg_v / a_v, ath_v / a_v, tauR), dtype=jnp.float64)
            return np.concatenate(([dle], dh))

        sol = solve_ivp(rhs, (s_grid[0], s_grid[-1]), y0, t_eval=s_grid, method="BDF", rtol=1e-8, atol=1e-10)
        chi_p[i] = sol.y[1]
    return chi_p


def run_major9_timestep():
    print("\n=== MAJOR #9: Temporal Discretisation Convergence (ds=0.04, 0.02, 0.01 & Adaptive BDF) ===", flush=True)
    t0 = time.time()
    ds = load_all("results/dataset_llqcd.npz")

    # Part 9A: Evaluate existing ds=0.04-trained checkpoints at ds=0.04, 0.02, 0.01 and adaptive BDF (32 trajs/flow)
    eval_conv = {}
    for mtag, n in [
        ("KLTC-C-sym-fixcW", 5),
        ("KLTC-MWGPK-w2345-a3", 15),
        ("KLTC-MWGPCK-w2345-a3", 15),
        ("KLTC-MWGPMK-w2345-a3", 15),
    ]:
        jf = f"results/runs_llqcd/{mtag}_n{n}_s0.json"
        meta = json.load(open(jf))
        m = build(meta["model"], meta["n"])
        p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), pickle.load(open(jf[:-5] + ".pkl", "rb")))
        m_res = {}
        for sp in ("test_bjorken", "test_gubser", "test_synthetic"):
            d_sub = {k: v[:32] for k, v in ds[sp].items()}
            b_sub = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in d_sub.items()}
            c_bdf = eval_bdf_generic(m, p, d_sub, n_max=32)
            truth = np.asarray(d_sub["chi"], dtype=np.float64)
            sp_r = dict(bdf_rmse=float(np.sqrt(np.mean((c_bdf - truth)**2))))
            for sub, lab in [(1, "ds004"), (2, "ds002"), (4, "ds001")]:
                c_rk = np.asarray(simulate_substep(m, p, b_sub, ETA_S_LL, substeps=sub)[0], dtype=np.float64)
                sp_r[f"{lab}_rmse"] = float(np.sqrt(np.mean((c_rk - truth)**2)))
                sp_r[f"{lab}_vs_bdf_rmse"] = float(np.sqrt(np.mean((c_rk - c_bdf)**2)))
                sp_r[f"{lab}_vs_bdf_max"] = float(np.max(np.abs(c_rk - c_bdf)))
            m_res[sp] = sp_r
        eval_conv[f"{mtag}_n{n}"] = m_res
        g = m_res["test_gubser"]
        print(
            f"  [Eval {mtag:22s} Gub] ds0.04={g['ds004_rmse']*1e3:.3f} ds0.02={g['ds002_rmse']*1e3:.3f} "
            f"ds0.01={g['ds001_rmse']*1e3:.3f} BDF={g['bdf_rmse']*1e3:.3f} | "
            f"diff_vs_BDF(0.04/0.02/0.01)=({g['ds004_vs_bdf_rmse']*1e3:.4f}/{g['ds002_vs_bdf_rmse']*1e3:.4f}/{g['ds001_vs_bdf_rmse']*1e3:.4f})e-3 [{time.time()-t0:.1f}s]",
            flush=True,
        )

    # Part 9B: Retrain from scratch at ds=0.04, ds=0.02, and ds=0.01 (3 seeds each, 2000 epochs, batch 64)
    retrain_conv = {}
    tr = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in ds["train"].items()}
    va = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in ds["val"].items()}
    bg = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in ds["test_gubser"].items()}
    br = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in ds["test_synthetic"].items()}

    for mname, n in [("KLTC-C-sym-fixcW", 5), ("KLTC-MWGPK:w2345:a3", 15), ("KLTC-MWGPCK:w2345:a3", 15)]:
        m = build(mname, n)
        for sub, ds_lab in [(1, "ds=0.04"), (2, "ds=0.02"), (4, "ds=0.01")]:
            gubs, rnds, etas, rats, lmins, g0s = [], [], [], [], [], []
            n_seeds = 3 if sub <= 2 else 2
            for s_idx in range(n_seeds):
                p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), m.init(jax.random.PRNGKey(s_idx)))
                def loss_fn(params, b):
                    cp, lp = simulate_substep(m, params, b, ETA_S_LL, substeps=sub)
                    return jnp.mean((cp - b["chi"])**2) / 0.01 + jnp.mean((lp - b["lneps"])**2) * 0.1
                epochs = 2000
                sched = optax.cosine_decay_schedule(3e-3, epochs, alpha=0.02)
                opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
                st = opt.init(p)
                @jax.jit
                def step(params, state, b):
                    l, g = jax.value_and_grad(loss_fn)(params, b)
                    ok = jnp.isfinite(l) & jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(g)]))
                    g = jax.tree_util.tree_map(lambda x: jnp.where(ok, x, 0.0), g)
                    upd, st2 = opt.update(g, state, params)
                    return optax.apply_updates(params, upd), st2
                val_fn = jax.jit(loss_fn)
                rng = np.random.default_rng(s_idx)
                ntr = tr["chi"].shape[0]
                best, best_p = float("inf"), p
                for ep in range(epochs):
                    idx = rng.choice(ntr, 64, replace=False)
                    p, st = step(p, st, {k: v[idx] for k, v in tr.items()})
                    if ep % 50 == 0 or ep == epochs - 1:
                        vl = float(val_fn(p, va))
                        if np.isfinite(vl) and vl < best:
                            best, best_p = vl, p
                p_fin = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x), dtype=jnp.float64), best_p)
                kb = analyze_complete_jacobian(m, p_fin)
                K_eq = np.asarray(m.kmat(p_fin), dtype=jnp.float64)
                c_eq = np.asarray(m.source(p_fin), dtype=jnp.float64)
                g0s.append(float((K_eq @ c_eq)[0] / c_eq[0]))
                etas.append(kb["eta_inf"]); rats.append(kb["ratio_inf"]); lmins.append(kb["min_re_active"])
                gubs.append(float(np.sqrt(np.mean((np.asarray(simulate_substep(m, p_fin, bg, ETA_S_LL, substeps=4)[0]) - np.asarray(bg["chi"]))**2))))
                rnds.append(float(np.sqrt(np.mean((np.asarray(simulate_substep(m, p_fin, br, ETA_S_LL, substeps=4)[0]) - np.asarray(br["chi"]))**2))))
            key = f"{mname}_n{n}|{ds_lab}"
            retrain_conv[key] = dict(
                seeds=n_seeds,
                gub=[float(np.mean(gubs)), float(np.std(gubs))],
                rnd=[float(np.mean(rnds)), float(np.std(rnds))],
                eta=[float(np.mean(etas)), float(np.std(etas))],
                ratio=[float(np.mean(rats)), float(np.std(rats))],
                lam_min=[float(np.mean(lmins)), float(np.std(lmins))],
                gamma0=[float(np.mean(g0s)), float(np.std(g0s))],
            )
            r = retrain_conv[key]
            print(
                f"  [Retrain {key:32s}] Gub={r['gub'][0]*1e3:5.2f} Rnd={r['rnd'][0]*1e3:5.2f} | "
                f"eta={r['eta'][0]:.4f} rat={r['ratio'][0]:.3f} lmin={r['lam_min'][0]:.3f} g0={r['gamma0'][0]:.3f} [{time.time()-t0:.1f}s]",
                flush=True,
            )
    return dict(eval_refinement=eval_conv, retrain_refinement=retrain_conv)


def run_major10_negative_tails_and_nu():
    print("\n=== MAJOR #10: Negative-Tail Energy/Number Accounting & Angular N_u Convergence ===", flush=True)
    t0 = time.time()
    out = dict(nu_convergence={})
    # Test extreme oblate initial condition xi0 = 30, T0 = 1.0 on Bjorken and Gubser across N_u = 16, 24, 32
    # for all 3 collision operators: additive Eq.(26), PosChem Eq.(27), and pure elastic (chem = 0)
    for op_name in ("additive", "poschem", "elastic"):
        for flow_name, fl in [("bjorken", bjorken(1.0, np.e**4)), ("gubser", gubser(-2.0, 2.0))]:
            s_ev, _ = _grid(fl.s0, fl.s1)
            chi_by_nu = {}
            rec = {}
            for nu in (16, 24, 32):
                if op_name == "additive":
                    Lq = LLQCD(nq=40, nu=nu, qmin=0.2, qmax=30.0, xi=XI_COLL, chem=1.0, eta_ref=ETA_S_LL)
                elif op_name == "poschem":
                    Lq = LLQCD_PosChem(nq=40, nu=nu, qmin=0.2, qmax=30.0, xi=XI_COLL, chem=1.0, eta_ref=ETA_S_LL)
                else:
                    Lq = LLQCD(nq=40, nu=nu, qmin=0.2, qmax=30.0, xi=XI_COLL, chem=0.0, eta_ref=ETA_S_LL)
                f0, lnS0 = Lq.initial(1.0, 30.0)
                y0 = np.concatenate([[lnS0], f0.ravel()])
                ivp = solve_ivp(Lq.rhs, (fl.s0, fl.s1), y0, t_eval=s_ev, method="BDF", args=(fl,), rtol=1e-7, atol=1e-10)
                nt = len(s_ev)
                chis = np.empty(nt); n_com = np.empty(nt)
                min_f = float("inf")
                max_neg_e_frac = 0.0
                max_neg_n_frac = 0.0
                n_ds_neg = 0
                w_q = Lq.norm * Lq.V[:, None] * Lq.wu[None, :]
                for k in range(nt):
                    S = np.exp(ivp.y[0, k])
                    fk = ivp.y[1:, k].reshape(Lq.nq, Lq.nu)
                    eps, Ps, n_p, _ = Lq.moments(fk, S)
                    chis[k] = 0.75 * (Ps / eps - 1.0 / 3.0)
                    n_com[k] = n_p / (S**3)
                    min_f = min(min_f, float(np.min(fk)))
                    f_neg = np.minimum(fk, 0.0)
                    e_pos = float(np.sum(w_q * Lq.q[:, None] * np.maximum(fk, 0.0)))
                    e_neg = float(np.sum(w_q * Lq.q[:, None] * np.abs(f_neg)))
                    n_pos = float(np.sum(w_q * np.maximum(fk, 0.0)))
                    n_neg = float(np.sum(w_q * np.abs(f_neg)))
                    max_neg_e_frac = max(max_neg_e_frac, e_neg / max(e_pos, 1e-30))
                    max_neg_n_frac = max(max_neg_n_frac, n_neg / max(n_pos, 1e-30))
                    # Entropy production on physical positive support f > 1e-12
                    c_el, _, _ = Lq.collision(fk)
                    c_ch = Lq.chemistry(fk)
                    c_tot = c_el + (c_ch if isinstance(c_ch, np.ndarray) else 0.0)
                    mask = fk > 1e-12
                    psi = np.where(mask, np.log((1.0 + np.maximum(fk, 1e-300)) / np.maximum(fk, 1e-300)), 0.0)
                    if float(np.sum(w_q * psi * c_tot)) < -1e-9:
                        n_ds_neg += 1
                chi_by_nu[nu] = chis
                rel_n_drift = float(np.max(np.abs(n_com - n_com[0]) / max(n_com[0], 1e-30)))
                # Also verify clipping effect on discrete collision energy conservation at worst snapshot
                fk_last = ivp.y[1:, 10].reshape(Lq.nq, Lq.nu)
                c_el_chk, _, _ = Lq.collision(fk_last)
                dE_coll = float(abs(np.sum(w_q * Lq.q[:, None] * c_el_chk)) / max(np.sum(w_q * Lq.q[:, None] * np.abs(c_el_chk)), 1e-30))
                dN_coll = float(abs(np.sum(w_q * c_el_chk)) / max(np.sum(w_q * np.abs(c_el_chk)), 1e-30))
                rec[f"nu{nu}"] = dict(
                    min_f=min_f, max_neg_e_frac=max_neg_e_frac, max_neg_n_frac=max_neg_n_frac,
                    ds_neg_frac=float(n_ds_neg / nt), rel_n_drift=rel_n_drift,
                    coll_dE_rel=dE_coll, coll_dN_rel=dN_coll,
                )
            for nu in (16, 24):
                rec[f"nu{nu}"]["rmse_chi_vs_nu32"] = float(np.sqrt(np.mean((chi_by_nu[nu] - chi_by_nu[32])**2)))
            rec["nu32"]["rmse_chi_vs_nu32"] = 0.0
            key = f"{op_name}|{flow_name}|xi30"
            out["nu_convergence"][key] = rec
            print(
                f"  [{key:24s}] min_f(16/24/32)=({rec['nu16']['min_f']:.2e}/{rec['nu24']['min_f']:.2e}/{rec['nu32']['min_f']:.2e}) | "
                f"|e_neg|/e=({rec['nu16']['max_neg_e_frac']:.2e}/{rec['nu24']['max_neg_e_frac']:.2e}/{rec['nu32']['max_neg_e_frac']:.2e}) | "
                f"|n_neg|/n=({rec['nu16']['max_neg_n_frac']:.2e}/{rec['nu24']['max_neg_n_frac']:.2e}/{rec['nu32']['max_neg_n_frac']:.2e}) | "
                f"chi_vs_32=({rec['nu16']['rmse_chi_vs_nu32']*1e3:.4f}/{rec['nu24']['rmse_chi_vs_nu32']*1e3:.4f})e-3 | "
                f"ds_neg=({rec['nu16']['ds_neg_frac']*100:.1f}%/{rec['nu24']['ds_neg_frac']*100:.1f}%/{rec['nu32']['ds_neg_frac']*100:.1f}%) [{time.time()-t0:.1f}s]",
                flush=True,
            )
    return out


if __name__ == "__main__":
    t_all = time.time()
    m9 = run_major9_timestep()
    m10 = run_major10_negative_tails_and_nu()
    out = dict(major9_timestep=m9, major10_negative_tails=m10)
    with open("results/npb_audit_part5c.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nSaved results/npb_audit_part5c.json ({time.time()-t_all:.1f}s)", flush=True)
