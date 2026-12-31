"""NPB Major Revision Audit Part 2 (optimised, unbuffered):
  - Major #3: Positivity (min f) and entropy-production (ds_el, ds_chem, ds_tot) audit of
              C_el + C_chem across Bjorken, Gubser, random, and non-RS trajectories at
              chem in {0, 0.5, 1.0, 2.0}; explicit extreme-anisotropy counterexample; and
              comparison with a positivity-preserving multiplicative chemical relaxation.
  - Major #4: Exact Gauss-Newton / trajectory Jacobian SVD identifiability analysis across
              observables (chi only vs chi+lneps vs +mw), training geometries, and truncations,
              plus projection of grad(eta/s) and grad(tau_pi T / (eta/s)) onto stiff/sloppy modes.
  - Minor #4: Independent physical pressure-bound monitoring (-1/4 <= chi <= 1/2) separated from
              numerical divergence (|chi| > 2) across all benchmark settings and saved runs.
"""
import glob
import json
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import pickle
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from scipy.integrate import solve_ivp

from lnnqgp.data import load_all, _grid, sample_xi
from lnnqgp.data_llqcd import ETA_S_LL, XI_COLL, make_solver
from lnnqgp.flows import bjorken, gubser, synthetic
from lnnqgp.llqcd import LLQCD


class LLQCD_PosChem(LLQCD):
    """Alternative unconditionally positivity-preserving, energy-conserving chemical relaxation:
       C_chem^pos[f](q, u) = (1/tau_chem) * [ (f_BE - fbar)_+ - (f / fbar) * (fbar - f_BE)_+ ].
    Properties:
      (1) Angular average equals (f_BE - fbar)/tau_chem -> identical exact discrete energy conservation;
      (2) Vanishes or is >= 0 whenever f = 0 -> preserves f >= 0 unconditionally in the continuum;
      (3) Loss factor (fbar - f_BE)_+ / fbar is bounded in [0, 1] -> no overflow;
      (4) Identical l >= 1 linearised collision operator around f_BE;
      (5) By Chebyshev's inequality, ds_chem^pos >= ds_chem^add for every positive anisotropic f."""
    def chemistry(self, f):
        if not self.chem:
            return 0.0
        fp = np.maximum(f, 0.0)
        fbar = 0.5 * (fp @ self.wu)
        T = self.landau_T(fbar)
        fbe = 1.0 / np.expm1(self.q / T)
        rate = T / (5.0 * self.eta_ref * self.chem)
        gain = np.maximum(fbe - fbar, 0.0)[:, None] * np.ones(self.nu)[None, :]
        loss_frac = np.where(fbar > fbe, (fbar - fbe) / np.maximum(fbar, 1e-300), 0.0)
        return rate * (gain - loss_frac[:, None] * fp)


def _positivity_worker(args):
    chem, kind, T0, init_spec, rseed, use_pos = args
    if use_pos:
        Lq = LLQCD_PosChem(nq=40, nu=16, qmax=30.0, xi=XI_COLL, chem=chem, eta_ref=ETA_S_LL)
    else:
        Lq = make_solver(chem=chem)
    if kind == "bjorken":
        flow = bjorken(1.0, np.e**4)
        init = init_spec
    elif kind == "gubser":
        flow = gubser(-2.0, 2.0)
        init = init_spec
    elif kind == "random":
        flow = synthetic(np.random.default_rng(rseed), s1=4.0)
        init = init_spec
    else:  # nonrs
        flow = bjorken(1.0, np.e**4)
        a2, a4 = init_spec
        init = lambda u, c2=a2, c4=a4: np.exp(c2 * (1.5 * u**2 - 0.5) + c4 * (35 * u**4 - 30 * u**2 + 3) / 8.0)

    s, _ = _grid(flow.s0, flow.s1)
    f0, lnS0 = Lq.initial(T0, init)
    y0 = np.concatenate([[lnS0], f0.ravel()])
    t_start = time.time()

    def rhs_guard(sv, y):
        if time.time() - t_start > 180.0:
            raise TimeoutError("stiff trajectory timeout")
        return Lq.rhs(sv, y, flow)

    try:
        sol = solve_ivp(rhs_guard, (flow.s0, flow.s1), y0, t_eval=s, method="BDF",
                        rtol=1e-6, atol=1e-9)
        if not sol.success:
            print(f"    [warn] chem={chem} pos={use_pos} {kind} failed: {sol.message}", flush=True)
            return None
    except Exception as exc:
        print(f"    [warn] chem={chem} pos={use_pos} {kind} exc: {exc}", flush=True)
        return None

    min_f = np.inf
    max_neg_energy_frac = 0.0
    min_ds_el = np.inf
    min_ds_ch = np.inf
    min_ds_tot = np.inf
    n_f_neg_1e5 = 0
    n_ch_neg = 0
    n_tot_neg = 0
    n_st = sol.y.shape[1]
    w = Lq.norm * Lq.V[:, None] * Lq.wu[None, :]
    wE = Lq.norm * (Lq.q * Lq.V)[:, None] * Lq.wu[None, :]
    for k in range(n_st):
        f = sol.y[1:, k].reshape(Lq.nq, Lq.nu)
        mf = float(np.min(f))
        if mf < min_f:
            min_f = mf
        if mf < -1e-5:
            n_f_neg_1e5 += 1
        neg_E = float(np.sum(wE * np.maximum(-f, 0.0)) / max(np.sum(wE * np.maximum(f, 0.0)), 1e-30))
        if neg_E > max_neg_energy_frac:
            max_neg_energy_frac = neg_E
        # Evaluate entropy production on the physical positive support (f > 1e-12) so 1e-300 log floors
        # from tiny spectral Gibbs undershoots do not create spurious ln(1e300)=690 artefacts!
        fp_col = np.maximum(f, 1e-300)
        C_el, _, _ = Lq.collision(fp_col)
        C_ch = Lq.chemistry(fp_col) if chem > 0 else np.zeros_like(f)
        pos_mask = f > 1e-12
        psi = np.where(pos_mask, np.log((1.0 + np.maximum(f, 1e-12)) / np.maximum(f, 1e-12)), 0.0)
        ds_el = float(np.sum(w * psi * C_el))
        ds_ch = float(np.sum(w * psi * C_ch)) if chem > 0 else 0.0
        ds_tot = ds_el + ds_ch
        if ds_el < min_ds_el: min_ds_el = ds_el
        if ds_ch < min_ds_ch: min_ds_ch = ds_ch
        if ds_tot < min_ds_tot: min_ds_tot = ds_tot
        if ds_ch < -1e-9: n_ch_neg += 1
        if ds_tot < -1e-9: n_tot_neg += 1

    return (kind, min_f, max_neg_energy_frac, n_f_neg_1e5, min_ds_el, min_ds_ch, min_ds_tot, n_ch_neg, n_tot_neg, n_st)


def _add_vs_pos_worker(args):
    kind, T0, xi0, rseed = args
    Lq_add = make_solver(chem=1.0)
    Lq_pos = LLQCD_PosChem(nq=40, nu=16, qmax=30.0, xi=XI_COLL, chem=1.0, eta_ref=ETA_S_LL)
    if kind == "bjorken":
        flow = bjorken(1.0, np.e**4)
    elif kind == "gubser":
        flow = gubser(-2.0, 2.0)
    else:
        flow = synthetic(np.random.default_rng(rseed), s1=4.0)
    s, half = _grid(flow.s0, flow.s1)
    try:
        sol_a = Lq_add.solve(flow, T0, xi0, s, dense_jac=True, mw=True)
        sol_p = Lq_pos.solve(flow, T0, xi0, s, dense_jac=True, mw=True)
    except Exception:
        return None
    if (sol_a["chi"].min() < -0.25 or sol_a["chi"].max() > 0.5 or
            sol_p["chi"].min() < -0.25 or sol_p["chi"].max() > 0.5):
        return None
    a, ath, asg = flow.rates_s(half)
    return dict(
        diff_chi=float(np.sqrt(np.mean((sol_a["chi"] - sol_p["chi"])**2))),
        diff_le=float(np.sqrt(np.mean((sol_a["lneps"] - sol_p["lneps"])**2))),
        chi=sol_p["chi"], lneps=sol_p["lneps"], a=a, ath=ath, asg=asg,
        g0=sol_p["g"][1:7, 0] / 10.0, mw0=sol_p["mw"][0],
    )


# ==============================================================================
# PART A: Major #3 - Positivity, Entropy Production, & Chemical Prescription
# ==============================================================================
def audit_positivity_and_entropy():
    t0 = time.time()
    print("=== Major #3: Positivity & Entropy Production Audit ===", flush=True)
    rng = np.random.default_rng(123)
    base_cases = []
    for _ in range(4):
        T0 = float(np.exp(rng.uniform(np.log(0.05), np.log(2.0)))) * 5 * ETA_S_LL
        base_cases.append(("bjorken", T0, float(sample_xi(rng)), 0))
    for _ in range(4):
        T0 = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
        base_cases.append(("gubser", T0, float(sample_xi(rng)), 0))
    for k in range(4):
        T0 = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
        base_cases.append(("random", T0, float(sample_xi(rng)), 900 + k))
    for k in range(4):
        T0 = float(np.exp(rng.uniform(np.log(0.1), np.log(1.5))))
        base_cases.append(("nonrs", T0, (float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-0.35, 0.35))), 0))

    chem_results = {}
    n_workers = min(os.cpu_count() or 4, 6)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for label, chem, use_pos in [
            ("chem=0.0 (elastic)", 0.0, False),
            ("chem=0.5 (add)", 0.5, False),
            ("chem=1.0 (add)", 1.0, False),
            ("chem=2.0 (add)", 2.0, False),
            ("chem=1.0 (pos)", 1.0, True),
        ]:
            jobs = [(chem, kind, T0, init_spec, rseed, use_pos) for (kind, T0, init_spec, rseed) in base_cases]
            res = [r for r in ex.map(_positivity_worker, jobs) if r is not None]
            min_f_all = min(r[1] for r in res)
            max_neg_E = max(r[2] for r in res)
            n_f_neg = sum(r[3] for r in res)
            min_ds_el = min(r[4] for r in res)
            min_ds_ch = min(r[5] for r in res)
            min_ds_tot = min(r[6] for r in res)
            n_ch_neg = sum(r[7] for r in res)
            n_tot_neg = sum(r[8] for r in res)
            n_st = sum(r[9] for r in res)
            chem_results[label] = dict(
                n_traj_ok=len(res), n_states=n_st,
                min_f=float(min_f_all),
                max_neg_energy_frac=float(max_neg_E),
                frac_states_f_lt_m1e5=float(n_f_neg / max(n_st, 1)),
                min_ds_el=float(min_ds_el), min_ds_chem=float(min_ds_ch), min_ds_tot=float(min_ds_tot),
                frac_ds_chem_neg=float(n_ch_neg / max(n_st, 1)),
                frac_ds_tot_neg=float(n_tot_neg / max(n_st, 1)),
            )
            print(f"  {label:18s}: ok={len(res):2d}/{len(base_cases)}, min_f={min_f_all:+.2e}, maxNegE={max_neg_E:.2e}, "
                  f"min_ds_el={min_ds_el:+.2e}, min_ds_ch={min_ds_ch:+.2e} (neg {100*n_ch_neg/max(n_st,1):4.1f}%), "
                  f"min_ds_tot={min_ds_tot:+.2e} (neg {100*n_tot_neg/max(n_st,1):4.1f}%) [{time.time()-t0:.1f}s]", flush=True)

    # Explicit extreme-anisotropy counterexample
    Lq1 = make_solver(chem=1.0)
    f_ext = np.exp(-30.0 * Lq1.u[None, :]**2) * (1.0 / np.expm1(0.5 * Lq1.q)[:, None])
    eps_ext, Ps_ext, _, _ = Lq1.moments(f_ext, 1.0)
    f_ext = f_ext * (1.0 / eps_ext)
    C_el_ext, _, _ = Lq1.collision(f_ext)
    C_ch_ext = Lq1.chemistry(f_ext)
    j_pole = 0
    fbar_ext = 0.5 * (f_ext @ Lq1.wu)
    T_ext = Lq1.landau_T(fbar_ext)
    fbe_ext = 1.0 / np.expm1(Lq1.q / T_ext)
    psi_ext = np.log((1.0 + f_ext) / f_ext)
    w = Lq1.norm * Lq1.V[:, None] * Lq1.wu[None, :]
    ds_el_ext = float(np.sum(w * psi_ext * C_el_ext))
    ds_ch_ext = float(np.sum(w * psi_ext * C_ch_ext))
    i_worst = int(np.argmin(C_ch_ext[:, j_pole]))
    counterexample = dict(
        description="Strongly oblate over-populated pancake f(q,u) ~ exp(-30 u^2)/(exp(q/2)-1), normalised to T=1",
        chi=float(0.75 * (Ps_ext / eps_ext - 1.0 / 3.0)),
        q_worst=float(Lq1.q[i_worst]),
        u_pole=float(Lq1.u[j_pole]),
        f_at_pole=float(f_ext[i_worst, j_pole]),
        fbar_minus_fbe=float(fbar_ext[i_worst] - fbe_ext[i_worst]),
        C_chem_at_pole=float(C_ch_ext[i_worst, j_pole]),
        C_el_at_pole=float(C_el_ext[i_worst, j_pole]),
        C_tot_at_pole=float(C_el_ext[i_worst, j_pole] + C_ch_ext[i_worst, j_pole]),
        chem_over_el_ratio_at_pole=float(abs(C_ch_ext[i_worst, j_pole]) / max(C_el_ext[i_worst, j_pole], 1e-30)),
        ds_el=ds_el_ext, ds_chem=ds_ch_ext, ds_tot=ds_el_ext + ds_ch_ext,
    )
    print(f"  [Counterexample] chi={counterexample['chi']:.3f}, f_pole={counterexample['f_at_pole']:.2e}, "
          f"C_chem={counterexample['C_chem_at_pole']:+.3e}, C_el={counterexample['C_el_at_pole']:+.3e}, "
          f"ds_ch={ds_ch_ext:+.3e}, ds_el={ds_el_ext:+.3e}", flush=True)

    # Compare additive vs positivity-preserving chemical relaxation (LLQCD_PosChem)
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from lnnqgp.models import build, simulate

    ds = load_all("results/dataset_llqcd.npz")
    presc_diffs, pos_batches = {}, {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for split, kind in [("test_bjorken", "bjorken"), ("test_gubser", "gubser"), ("test_synthetic", "random")]:
            d = ds[split]
            jobs = [(kind, float(d["T0"][i]), float(d["xi0"][i]), 7000 + i) for i in range(12)]
            res = [r for r in ex.map(_add_vs_pos_worker, jobs) if r is not None]
            d_chi = np.array([r["diff_chi"] for r in res])
            d_le = np.array([r["diff_le"] for r in res])
            presc_diffs[split] = dict(
                n=len(res),
                rmse_chi_add_vs_pos=float(np.sqrt(np.mean(d_chi**2))),
                max_traj_rmse_chi=float(np.max(d_chi)),
                rmse_lneps_add_vs_pos=float(np.sqrt(np.mean(d_le**2))),
            )
            pos_batches[split] = {
                k: jnp.asarray(np.stack([r[k] for r in res]))
                for k in ("chi", "lneps", "a", "ath", "asg", "g0", "mw0")
            }
            print(f"  [Add vs Pos chem] {split:15s}: n={len(res):2d}, RMSE_chi={presc_diffs[split]['rmse_chi_add_vs_pos']*1e3:.2f}e-3 [{time.time()-t0:.1f}s]", flush=True)

    pos_eval = {}
    for mtag, n in [("DNMR", 1), ("aHydro", 1), ("RSH", 3), ("KLTC-C-sym-fixcW", 5),
                    ("KLTC-MWGPK-w2345-a3", 15), ("KLTC-MWGPCK-w2345-a3", 15), ("KLTC-MWGPMK-w2345-a3", 15)]:
        jsons = sorted(glob.glob(f"results/runs_llqcd/{mtag}_n{n}_s*.json"))
        if not jsons:
            continue
        meta0 = json.load(open(jsons[0]))
        real_name = re.sub(r"-ns[0-9.]+$", "", meta0["model"])
        m = build("KLTC-phys" if real_name == "RSH" else real_name, meta0["n"])
        res_m = {}
        for split, b in pos_batches.items():
            rmses = []
            for jf in jsons:
                pk = jf[:-5] + ".pkl"
                params = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(pk, "rb"))) if os.path.exists(pk) else {}
                chi_p, _ = simulate(m, params, b, ETA_S_LL)
                rmses.append(float(np.sqrt(np.mean((np.asarray(chi_p) - np.asarray(b["chi"]))**2))))
            res_m[split] = [float(np.mean(rmses)), float(np.std(rmses))]
        pos_eval[f"{mtag}_n{n}"] = res_m
        print(f"  [Eval on PosChem] {mtag:24s}: Bj={res_m['test_bjorken'][0]*1e3:.2f}, Gub={res_m['test_gubser'][0]*1e3:.2f}, Rnd={res_m['test_synthetic'][0]*1e3:.2f} (x1e-3)", flush=True)

    return dict(
        chem_positivity_entropy=chem_results,
        extreme_counterexample=counterexample,
        additive_vs_positivity_preserving=presc_diffs,
        models_on_positivity_preserving=pos_eval,
    )


# ==============================================================================
# PART B: Major #4 - Exact Trajectory Jacobian SVD Identifiability Analysis
# ==============================================================================
def pack_independent(params):
    import jax.numpy as jnp
    specs, vecs = [], []
    for k in sorted(params.keys()):
        arr = np.asarray(params[k], dtype=np.float64)
        if k == "L" or (k.startswith("L") and k[1:].isdigit()):
            m = arr.shape[0]
            tril_idx = np.tril_indices(m)
            vals = arr[tril_idx]
            specs.append((k, "tril", m, len(vals)))
            vecs.append(vals)
        else:
            vals = arr.ravel()
            specs.append((k, "full", arr.shape, len(vals)))
            vecs.append(vals)
    return jnp.asarray(np.concatenate(vecs), dtype=jnp.float64), specs


def unpack_independent(theta, specs):
    import jax.numpy as jnp
    out, pos = {}, 0
    for k, kind, shape_info, length in specs:
        chunk = theta[pos:pos + length]
        pos += length
        if kind == "tril":
            m = shape_info
            mat = jnp.zeros((m, m), dtype=theta.dtype)
            mat = mat.at[np.tril_indices(m)].set(chunk)
            out[k] = mat
        else:
            out[k] = chunk.reshape(shape_info)
    return out


def svd_analysis_one(model, params, batch, eta_s, mode="chi_lneps", has_kubo=True):
    import jax
    import jax.numpy as jnp
    from lnnqgp.models import simulate
    theta0, specs = pack_independent(params)
    n_p = int(theta0.shape[0])
    b64 = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in batch.items()}
    N_pts = b64["chi"].size
    tmap = getattr(model, "tmap", None)

    def resid_fn(theta):
        p = unpack_independent(theta, specs)
        if mode == "chi_lneps_mw" and tmap is not None and "mw" in b64:
            chi_p, le_p, hs = simulate(model, p, b64, eta_s, return_h=True)
            idx = jnp.asarray([t[0] for t in tmap if t[0] != 0])
            tgt = jnp.stack([b64["mw"][:, :, t[1], t[2]] for t in tmap if t[0] != 0], -1)
            r_chi = (chi_p - b64["chi"]).ravel() / jnp.sqrt(0.01 * N_pts)
            r_le = (le_p - b64["lneps"]).ravel() * jnp.sqrt(0.1 / N_pts)
            r_mw = (hs[:, :, idx] - tgt).ravel() * jnp.sqrt(0.3 / (0.01 * tgt.size))
            return jnp.concatenate([r_chi, r_le, r_mw])
        chi_p, le_p = simulate(model, p, b64, eta_s)
        r_chi = (chi_p - b64["chi"]).ravel() / jnp.sqrt(0.01 * N_pts)
        if mode == "chi_only":
            return r_chi
        r_le = (le_p - b64["lneps"]).ravel() * jnp.sqrt(0.1 / N_pts)
        return jnp.concatenate([r_chi, r_le])

    J = np.asarray(jax.jit(jax.jacfwd(resid_fn))(theta0), dtype=np.float64)
    _, svals, Vt = np.linalg.svd(J, full_matrices=False)
    smax = float(svals[0]) if len(svals) > 0 else 1.0
    rel_s = svals / smax
    n_zero = int(np.sum(rel_s <= 1e-10))
    nonzero_s = svals[rel_s > 1e-10]
    info = dict(
        n_params=n_p, smax=smax, smin=float(svals[-1]),
        svals_rel=rel_s.tolist(),
        rank_1e2=int(np.sum(rel_s > 1e-2)),
        rank_1e3=int(np.sum(rel_s > 1e-3)),
        rank_1e6=int(np.sum(rel_s > 1e-6)),
        n_structural_zero=n_zero,
        cond_all=float(svals[0] / svals[-1]) if svals[-1] > 1e-14 else float("inf"),
        cond_nonzero=float(nonzero_s[0] / nonzero_s[-1]) if len(nonzero_s) > 0 else float("inf"),
    )

    if has_kubo and hasattr(model, "kmat") and hasattr(model, "source"):
        e0 = jnp.zeros(model.n, dtype=jnp.float64).at[0].set(1.0)
        def kubo_obs(theta):
            p = unpack_independent(theta, specs)
            K = model.kmat(p) + 1e-12 * jnp.eye(model.n, dtype=jnp.float64)
            c = model.source(p)
            v1 = jnp.linalg.solve(K, c)
            v2 = jnp.linalg.solve(K, v1)
            I0_n = jnp.dot(e0, v1)
            I1_n = jnp.dot(e0, v2)
            return -2.5 * float(eta_s) * I0_n, -2.0 * I1_n / (I0_n**2)

        eta_val, ratio_val = kubo_obs(theta0)
        g_eta = np.asarray(jax.grad(lambda th: kubo_obs(th)[0])(theta0), dtype=np.float64)
        g_rat = np.asarray(jax.grad(lambda th: kubo_obs(th)[1])(theta0), dtype=np.float64)

        def proj_stats(g, val):
            c_v = Vt @ g
            gn2 = float(np.sum(c_v**2))
            if gn2 < 1e-30:
                return dict(val=float(val), frac_stiff_1e2=0.0, frac_stiff_1e3=0.0, frac_null=0.0, rel_se_per_unit_res=0.0)
            mask = rel_s > 1e-6
            se = float(np.sqrt(np.sum((c_v[mask] / svals[mask])**2)))
            return dict(
                val=float(val),
                frac_stiff_1e2=float(np.sum(c_v[rel_s > 1e-2]**2) / gn2),
                frac_stiff_1e3=float(np.sum(c_v[rel_s > 1e-3]**2) / gn2),
                frac_null=float(np.sum(c_v[rel_s <= 1e-10]**2) / gn2),
                se_per_unit_res=se,
                rel_se_per_unit_res=float(se / abs(float(val))),
            )

        info["kubo_eta_s"] = proj_stats(g_eta, eta_val)
        info["kubo_ratio"] = proj_stats(g_rat, ratio_val)
    return info


def run_svd_identifiability():
    import jax
    jax.config.update("jax_enable_x64", True)
    from lnnqgp.models import build
    t0 = time.time()
    print("\n=== Major #4: Exact Trajectory Jacobian SVD Identifiability Analysis ===", flush=True)
    out = {}

    for label, dpath, rdir, eta_v in [
        ("rta", "results/dataset.npz", "results/runs", 0.2),
        ("diff", "results/dataset_diff.npz", "results/runs_diff", 0.2),
    ]:
        ds = load_all(dpath)
        b_bj = {k: v[:48] for k, v in ds["train"].items() if k in ("chi", "lneps", "a", "ath", "asg", "g0")}
        for n in (2, 3, 5):
            jf = f"{rdir}/KLTC-phys-lin-fixcW_n{n}_s0.json"
            if not os.path.exists(jf):
                continue
            m = build("KLTC-phys-lin-fixcW", n)
            params = pickle.load(open(jf[:-5] + ".pkl", "rb"))
            for mode in ("chi_only", "chi_lneps"):
                key = f"{label}|KLTC-phys-lin-fixcW_n{n}|bjorken|{mode}"
                res = svd_analysis_one(m, params, b_bj, eta_v, mode=mode, has_kubo=False)
                out[key] = res
                print(f"  [SVD] {key:55s} P={res['n_params']:2d} s_rel={[round(x, 4) for x in res['svals_rel']]} cond={res['cond_all']:.1f}", flush=True)

    ds_ll = load_all("results/dataset_llqcd.npz")
    ds_mg = load_all("results/dataset_llqcd_multigeom.npz")
    ds_st = load_all("results/dataset_llqcd_static.npz")
    def take_sub(split_dict, n_take=48):
        keys = [k for k in ("chi", "lneps", "a", "ath", "asg", "g0", "mw0", "mw") if k in split_dict]
        return {k: split_dict[k][:n_take] for k in keys}
    def take_stratified(split_dict, n_half=24):
        n_tot = split_dict["chi"].shape[0]
        idx = np.concatenate([np.arange(n_half), np.arange(n_tot - n_half, n_tot)])
        keys = [k for k in ("chi", "lneps", "a", "ath", "asg", "g0", "mw0", "mw") if k in split_dict]
        return {k: split_dict[k][idx] for k in keys}

    b_bj = take_sub(ds_ll["train"], 48)
    b_mg = take_stratified(ds_mg["train"], 24)
    b_st = take_stratified(ds_st["train"], 24)

    ll_cases = [
        ("KLTC-C-sym-fixcW", 3, "results/runs_llqcd/KLTC-C-sym-fixcW_n3_s0"),
        ("KLTC-C-sym-fixcW", 5, "results/runs_llqcd/KLTC-C-sym-fixcW_n5_s0"),
        ("KLTC-MWGPK:w2345:a3", 15, "results/runs_llqcd/KLTC-MWGPK-w2345-a3_n15_s0"),
        ("KLTC-MWGPCK:w2345:a3", 15, "results/runs_llqcd/KLTC-MWGPCK-w2345-a3_n15_s0"),
    ]
    for mname, n, stem in ll_cases:
        m = build(mname, n)
        params = pickle.load(open(stem + ".pkl", "rb"))
        modes_batches = [
            ("bjorken", b_bj, "chi_only"),
            ("bjorken", b_bj, "chi_lneps"),
            ("bjorken+random", b_mg, "chi_lneps"),
            ("bjorken+static", b_st, "chi_lneps"),
        ]
        if mname.startswith("KLTC-MW") and "mw" in b_bj:
            modes_batches.append(("bjorken", b_bj, "chi_lneps_mw"))
        for bname, batch, mode in modes_batches:
            key = f"llqcd|{mname}_n{n}|{bname}|{mode}"
            res = svd_analysis_one(m, params, batch, ETA_S_LL, mode=mode, has_kubo=True)
            out[key] = res
            ke, kr = res["kubo_eta_s"], res["kubo_ratio"]
            print(f"  [SVD] {key:62s} P={res['n_params']:2d} r>1e-2:{res['rank_1e2']:2d} r>1e-3:{res['rank_1e3']:2d} zero:{res['n_structural_zero']:2d} "
                  f"| eta_stiff={100*ke['frac_stiff_1e2']:5.1f}% (rSE={ke['rel_se_per_unit_res']:.2f}) "
                  f"| rat_stiff={100*kr['frac_stiff_1e2']:5.1f}% (rSE={kr['rel_se_per_unit_res']:.2f}) [{time.time()-t0:.1f}s]", flush=True)
    return out


# ==============================================================================
# PART C: Minor #4 - Independent Physical Pressure-Bound Audit (-1/4 <= chi <= 1/2)
# ==============================================================================
def audit_pressure_bounds():
    print("\n=== Minor #4: Independent Physical Pressure-Bound Audit (-1/4 <= chi <= 1/2) ===", flush=True)
    TOL = 1e-6
    gt_audit = {}
    for dpath in sorted(glob.glob("results/dataset*.npz")):
        tag = os.path.basename(dpath)
        ds = load_all(dpath)
        split_info = {}
        for split, d in ds.items():
            if "chi" not in d:
                continue
            chi = d["chi"]
            viol = (chi.min(1) < -0.25 - TOL) | (chi.max(1) > 0.5 + TOL)
            split_info[split] = dict(n=int(chi.shape[0]), frac_viol=float(viol.mean()),
                                     min_chi=float(chi.min()), max_chi=float(chi.max()))
        gt_audit[tag] = split_info

    run_dirs = [
        ("rta", "results/runs"),
        ("diff", "results/runs_diff"),
        ("etaT", "results/runs_etaT"),
        ("nonrs", "results/runs_nonrs"),
        ("coupled", "results/runs_coupled"),
        ("llqcd", "results/runs_llqcd"),
        ("llqcd_rev", "results/runs_llqcd_rev"),
        ("llqcd_multigeom", "results/runs_llqcd_multigeom"),
    ]
    model_audit = {}
    for tag, rdir in run_dirs:
        if not os.path.isdir(rdir):
            continue
        by_model = {}
        for jf in sorted(glob.glob(f"{rdir}/*.json")):
            meta = json.load(open(jf))
            mkey = f"{meta['model']}_n{meta['n']}"
            pf = jf[:-5] + "_pred.npz"
            if not os.path.exists(pf):
                continue
            pred = np.load(pf)
            for split in ("test_bjorken", "test_gubser", "test_synthetic"):
                ck = f"{split}/chi"
                if ck not in pred:
                    continue
                chi_p = pred[ck]
                le_p = pred[f"{split}/lneps"]
                div = (~np.isfinite(chi_p).all(1)) | (~np.isfinite(le_p).all(1)) | (np.abs(np.nan_to_num(chi_p, nan=9.0)) > 2.0).any(1)
                good = ~div
                if good.any():
                    cg = chi_p[good]
                    exc = np.maximum(np.maximum(0.0, -0.25 - cg.min(1)), np.maximum(0.0, cg.max(1) - 0.5))
                    f_bviol = float((exc > TOL).mean())
                    max_exc = float(exc.max())
                else:
                    f_bviol, max_exc = 1.0, float("nan")
                by_model.setdefault(mkey, {}).setdefault(split, []).append((float(div.mean()), f_bviol, max_exc))

        summary = {}
        for mkey, sp_dict in sorted(by_model.items()):
            summary[mkey] = {}
            for split, vals in sp_dict.items():
                arr = np.array(vals, dtype=float)
                summary[mkey][split] = dict(
                    seeds=len(vals),
                    frac_diverged=float(np.mean(arr[:, 0])),
                    frac_bound_viol=float(np.mean(arr[:, 1])),
                    max_bound_exc=float(np.nanmax(arr[:, 2])) if np.any(np.isfinite(arr[:, 2])) else float("nan"),
                )
        model_audit[tag] = summary
        if tag in ("rta", "llqcd"):
            print(f"  --- Setting: {tag} ---", flush=True)
            for mkey, s in summary.items():
                if any(s[sp]["frac_bound_viol"] > 0 or s[sp]["frac_diverged"] > 0 for sp in s) or any(
                    mkey.startswith(p) for p in ("DNMR", "aHydro", "RSH", "KLTC-C-sym-fixcW_n5", "KLTC-MWGPK:w2345:a3", "KLTC-MWGPCK:w2345:a3", "KLTC-MWGPMK:w2345:a3", "KLTC-phys_n3", "NODE-K_n8")
                ):
                    parts = []
                    for sp, sn in [("test_bjorken", "Bj"), ("test_gubser", "Gub"), ("test_synthetic", "Rnd")]:
                        if sp in s:
                            parts.append(f"{sn}: div={100*s[sp]['frac_diverged']:4.1f}% bviol={100*s[sp]['frac_bound_viol']:4.1f}% (exc={s[sp]['max_bound_exc']:.3f})")
                    print(f"    {mkey:32s} " + " | ".join(parts), flush=True)
    return dict(ground_truth=gt_audit, models=model_audit)


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    res_m4 = audit_pressure_bounds()
    res_p4 = run_svd_identifiability()
    res_p3 = audit_positivity_and_entropy()
    out = dict(
        major3_positivity_entropy=res_p3,
        major4_svd_identifiability=res_p4,
        minor4_pressure_bounds=res_m4,
    )
    with open("results/npb_audit_part2.json", "w") as f:
        json.dump(out, f, indent=1)
    print("\nSaved results/npb_audit_part2.json", flush=True)
