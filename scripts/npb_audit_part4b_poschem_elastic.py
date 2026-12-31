"""NPB Targeted Revision Audit Part 4b:
Full representative Table 3 benchmarks under two strictly positive kinetic operators:
  (1) LLQCD_PosChem (Eq. 27): leading-log elastic Fokker-Planck + unconditionally
      positivity-preserving, energy-conserving gain-loss chemical relaxation.
  (2) Pure Elastic LLQCD (chem = 0, Eq. 25 alone): strictly gluon-number-conserving
      leading-log Yang-Mills Fokker-Planck with dynamical chemical potential mu(t) < 0
      and zero phenomenological chemical relaxation term.

Generates cached datasets (64 train / 16 val / 32 test_bjorken / 32 test_gubser / 32 test_random
each), verifies positivity, entropy production, and gluon-number conservation, evaluates all
physical baselines (DNMR, aHydro, RSH, LL-DNMR, LL-BRSSS, MW-Galerkin BDF), trains 10 learned
architectures strictly on Bjorken flow (3 seeds each, float64), and audits complete-Jacobian
Kubo convergence, complete monotonicity, pure-P4 SO(3) leakage, and physical pressure bounds.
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
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from lnnqgp.data import _grid
from lnnqgp.data_llqcd import ETA_S_LL, XI_COLL, make_solver, _jobs
from lnnqgp.flows import bjorken, gubser, synthetic
from lnnqgp.llqcd import LLQCD


class LLQCD_PosChem(LLQCD):
    """Leading-log elastic Fokker-Planck + unconditionally positivity-preserving,
    energy-conserving gain-loss chemical relaxation proxy (Eq. 27):
        C_chem^pos[f](p,u) = [(f_BE(p/T) - fbar(p))_+ - (f(p,u)/fbar(p)) (fbar(p) - f_BE(p/T))_+] / tau_chem.
    Preserves exact l=0 angular average, exact discrete energy, exact l>=1 linearisation,
    f >= 0, and obeys sdot_chem^pos >= sdot_chem by Chebyshev's inequality.
    """
    def chemistry(self, f):
        if not self.chem:
            return 0.0
        fpos = np.maximum(f, 0.0)
        fbar = np.maximum(0.5 * (fpos @ self.wu), 1e-300)
        T = self.landau_T(fbar)
        fbe = 1.0 / np.expm1(self.q / T)
        rate = T / (5.0 * self.eta_ref * self.chem)
        gain = np.maximum(fbe - fbar, 0.0)[:, None] * np.ones((1, self.nu))
        loss = np.maximum(fbar - fbe, 0.0)[:, None] * (fpos / fbar[:, None])
        return rate * (gain - loss)


def _solve_one(job):
    from scipy.integrate import solve_ivp
    from lnnqgp.multiweight import moments_from_f
    mode, kind, T0, xi0, seed = job
    if mode == "poschem":
        Lq = LLQCD_PosChem(nq=40, nu=16, qmin=0.2, qmax=30.0, xi=XI_COLL, chem=1.0, eta_ref=ETA_S_LL)
    elif mode == "elastic":
        Lq = make_solver(nq=40, nu=16, qmax=30.0, chem=0.0)
    else:
        raise ValueError(mode)
    if kind == "bjorken":
        flow = bjorken(1.0, np.e**4)
    elif kind == "gubser":
        flow = gubser(-2.0, 2.0)
    else:
        flow = synthetic(np.random.default_rng(seed), s1=4.0)
    s, half = _grid(flow.s0, flow.s1)
    try:
        f0, lnS0 = Lq.initial(T0, xi0)
        y0 = np.concatenate([[lnS0], f0.ravel()])
        ivp = solve_ivp(Lq.rhs, (flow.s0, flow.s1), y0, t_eval=s, method="BDF", args=(flow,),
                        rtol=1e-6, atol=1e-9)
        if not ivp.success or ivp.y.shape[1] != len(s):
            return None
    except Exception:
        return None
    nt = len(s)
    chi_arr = np.empty(nt, dtype=np.float64)
    lneps_arr = np.empty(nt, dtype=np.float64)
    n_com = np.empty(nt, dtype=np.float64)
    r2_traj = np.empty(nt, dtype=np.float64)
    min_f = float("inf")
    n_neg_cells, n_tot_cells = 0, 0
    n_ds_neg, n_ds_chk = 0, 0
    w_q = Lq.norm * Lq.V[:, None] * Lq.wu[None, :]
    g0, mw0 = None, None
    for k in range(nt):
        S = np.exp(ivp.y[0, k])
        fk = ivp.y[1:, k].reshape(Lq.nq, Lq.nu)
        eps, Ps, n_phys, Fu = Lq.moments(fk, S)
        chi_arr[k] = 0.75 * (Ps / eps - 1.0 / 3.0)
        lneps_arr[k] = np.log(eps)
        n_com[k] = n_phys / (S**3)
        mw_k = moments_from_f(Lq, fk, S)
        r2_traj[k] = mw_k[0, 0]
        if k == 0:
            g0 = Lq.legendre_g(Fu)[1:7] / 10.0
            mw0 = mw_k
        cur_min = float(np.min(fk))
        if cur_min < min_f:
            min_f = cur_min
        n_neg_cells += int(np.sum(fk < -1e-12))
        n_tot_cells += fk.size
        if k % 5 == 0:
            c_el, _, _ = Lq.collision(fk)
            c_ch = Lq.chemistry(fk)
            c_tot = c_el + (c_ch if isinstance(c_ch, np.ndarray) else 0.0)
            mask = fk > 1e-12
            psi = np.where(mask, np.log((1.0 + np.maximum(fk, 1e-300)) / np.maximum(fk, 1e-300)), 0.0)
            ds_tot = float(np.sum(w_q * psi * c_tot))
            n_ds_chk += 1
            if ds_tot < -1e-9:
                n_ds_neg += 1

    if not np.all(np.isfinite(chi_arr)) or chi_arr.min() < -0.25 or chi_arr.max() > 0.5:
        return None
    frac_neg_cells = float(n_neg_cells / max(n_tot_cells, 1))
    rel_n_drift = float(np.max(np.abs(n_com - n_com[0]) / max(n_com[0], 1e-30)))
    a, ath, asg = flow.rates_s(half)
    return dict(
        chi=chi_arr, lneps=lneps_arr, a=a, ath=ath, asg=asg,
        T0=T0, xi0=xi0, g0=g0, mw0=mw0,
        min_f=min_f, frac_neg_cells=frac_neg_cells, rel_n_drift=rel_n_drift,
        r2_min=float(np.min(r2_traj)), r2_max=float(np.max(r2_traj)),
        n_ds_neg=n_ds_neg, n_ds_chk=n_ds_chk,
    )


def build_or_load_dataset(mode, cache_path, n_train=64, n_val=16, n_test=32, seed=42):
    if os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=False)
        sets = {}
        for sp in ("train", "val", "test_bjorken", "test_gubser", "test_synthetic"):
            sets[sp] = {k.split("/")[1]: z[k] for k in z.files if k.startswith(f"{sp}/")}
        diag = json.loads(str(z["__diag_json__"]))
        print(f"  Loaded cached {cache_path}", flush=True)
        return sets, diag

    t0 = time.time()
    rng = np.random.default_rng(seed)
    targets = {
        "train": ("bjorken", n_train, int(n_train * 1.15) + 4),
        "val": ("bjorken", n_val, int(n_val * 1.2) + 4),
        "test_bjorken": ("bjorken", n_test, int(n_test * 1.15) + 4),
        "test_gubser": ("gubser", n_test, int(n_test * 1.2) + 4),
        "test_synthetic": ("synthetic", n_test, int(n_test * 1.6) + 8),
    }
    n_workers = min(os.cpu_count() or 4, 6)
    sets, diag = {}, {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for sp, (kind, n_need, n_gen) in targets.items():
            raw_jobs = _jobs(kind, n_gen, rng)
            jobs = [(mode, j[0], float(j[1]), float(j[2]), int(j[3])) for j in raw_jobs]
            res = [r for r in ex.map(_solve_one, jobs) if r is not None]
            if len(res) < n_need:
                raise RuntimeError(f"{mode}/{sp}: only {len(res)}/{n_need} trajectories succeeded")
            res = res[:n_need]
            keys = ("chi", "lneps", "a", "ath", "asg", "T0", "xi0", "g0", "mw0")
            sets[sp] = {k: np.stack([it[k] for it in res]) for k in keys}
            diag[sp] = dict(
                n=len(res),
                min_f=float(min(it["min_f"] for it in res)),
                max_frac_neg_cells=float(max(it["frac_neg_cells"] for it in res)),
                max_rel_n_drift=float(max(it["rel_n_drift"] for it in res)),
                r2_range=[float(min(it["r2_min"] for it in res)), float(max(it["r2_max"] for it in res))],
                ds_neg_frac=float(sum(it["n_ds_neg"] for it in res) / max(sum(it["n_ds_chk"] for it in res), 1)),
            )
            print(
                f"  [{mode:7s}] {sp:15s}: n={len(res):2d}, min_f={diag[sp]['min_f']:+.2e}, "
                f"ds_neg={diag[sp]['ds_neg_frac']*100:.2f}%, r2 in [{diag[sp]['r2_range'][0]:.2f}, {diag[sp]['r2_range'][1]:.2f}], "
                f"dn/n={diag[sp]['max_rel_n_drift']:.2e} [{time.time()-t0:.1f}s]",
                flush=True,
            )
    flat = {"__diag_json__": np.array(json.dumps(diag))}
    for sp, d in sets.items():
        for k, v in d.items():
            flat[f"{sp}/{k}"] = v
    np.savez_compressed(cache_path, **flat)
    print(f"  Saved {cache_path} ({time.time()-t0:.1f}s)", flush=True)
    return sets, diag


def run_benchmark(mode, sets, diag, tc, p_gal):
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import optax
    from lnnqgp.models import build, simulate
    from npb_audit_part3ab import build_ll_hydro, eval_model_on_splits, eval_ode_bdf
    from npb_audit_part4a_kubo_stability import analyze_complete_jacobian

    t0 = time.time()
    print(f"\n================ BENCHMARK: {mode.upper()} ================", flush=True)

    def eval_with_bounds(model, params, splits_dict):
        out = {}
        for sp in ("test_bjorken", "test_gubser", "test_synthetic"):
            b = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in splits_dict[sp].items()}
            chi_p, _ = simulate(model, params, b, ETA_S_LL)
            cp = np.asarray(chi_p, dtype=np.float64)
            ct = np.asarray(b["chi"], dtype=np.float64)
            ok = np.all(np.isfinite(cp), axis=1) & (np.max(np.abs(cp), axis=1) <= 2.0)
            div_frac = float(1.0 - np.mean(ok))
            if np.any(ok):
                c_ok, t_ok = cp[ok], ct[ok]
                rmse = float(np.sqrt(np.mean((c_ok - t_ok)**2)))
                viol = (c_ok < -0.25 - 1e-6) | (c_ok > 0.5 + 1e-6)
                bv_frac = float(np.mean(np.any(viol, axis=1)))
                bv_exc = float(np.max(np.maximum(0.0, np.maximum(-0.25 - c_ok, c_ok - 0.5))))
            else:
                rmse, bv_frac, bv_exc = float("nan"), 1.0, float("nan")
            out[sp] = dict(rmse_chi=rmse, div_frac=div_frac, bv_frac=bv_frac, bv_exc=bv_exc)
        return out

    def p4_leakage(model, params):
        if model.dh is None or not params:
            return 0.0
        # Pure infinitesimal l=4 static impulse test via exact matrix exponential of complete Jacobian
        from scipy.linalg import expm
        tauR = 5.0 * ETA_S_LL
        z0 = jnp.zeros((1,), dtype=jnp.float64)
        t0_j = jnp.array([tauR], dtype=jnp.float64)
        J_h = np.asarray(
            jax.jacfwd(lambda hv: model.dh(params, hv[None, :], z0, z0, t0_j)[0])(jnp.zeros(model.n, dtype=jnp.float64)),
            dtype=jnp.float64,
        )
        K = -tauR * J_h
        # Build unit pure l=4 perturbation vector (index 1 for single-weight; l=4 block indices for multi-weight)
        h_init = np.zeros(model.n, dtype=np.float64)
        if hasattr(model, "tmap") and model.tmap is not None:
            # MW models: tmap entries are (state_idx, weight_idx, harm_idx) with harm_idx=2 for l=4
            l4_idxs = [t[0] for t in model.tmap if t[2] == 2]
            for idx in l4_idxs:
                h_init[idx] = 1.0
        elif model.n >= 2:
            h_init[1] = 1.0
        else:
            return 0.0
        ts = np.linspace(0.0, 12.0 * tauR, 301)
        g2 = np.array([float((expm(-K * ti / tauR) @ h_init)[0]) for ti in ts])
        return float(np.max(np.abs(g2)))

    def train_model(model_name, n, seed, epochs=2500, lr=3e-3, batch_size=32):
        model = build(model_name, n)
        params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), model.init(jax.random.PRNGKey(seed)))
        tr = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in sets["train"].items()}
        va = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in sets["val"].items()}

        def loss_fn(p, b):
            chi_p, le_p = simulate(model, p, b, ETA_S_LL)
            return jnp.mean((chi_p - b["chi"])**2) / 0.01 + jnp.mean((le_p - b["lneps"])**2) * 0.1 + model.reg(p)

        sched = optax.cosine_decay_schedule(lr, epochs, alpha=0.02)
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
        state = opt.init(params)

        @jax.jit
        def step(p, st, b):
            l, g = jax.value_and_grad(loss_fn)(p, b)
            ok = jnp.isfinite(l) & jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(g)]))
            g = jax.tree_util.tree_map(lambda x: jnp.where(ok, x, 0.0), g)
            upd, st2 = opt.update(g, st, p)
            return optax.apply_updates(p, upd), st2, l

        val_fn = jax.jit(loss_fn)
        rng = np.random.default_rng(seed)
        ntr = tr["chi"].shape[0]
        best, best_p = float("inf"), params
        for ep in range(epochs):
            idx = rng.choice(ntr, min(batch_size, ntr), replace=False)
            b = {k: v[idx] for k, v in tr.items()}
            params, state, _ = step(params, state, b)
            if ep % 50 == 0 or ep == epochs - 1:
                vl = float(val_fn(params, va))
                if np.isfinite(vl) and vl < best:
                    best, best_p = vl, params
        p64 = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x), dtype=jnp.float64), best_p)
        return model, p64

    results = dict(dataset_diag=diag, baselines={}, learned={})

    # 1. Zero-parameter physical baselines
    m_dnmr_ll = build_ll_hydro("LL-DNMR", tc["eta_s"], tc["R_pi"], tc["tau_pipi_over_taupi"])
    m_brsss_ll = build_ll_hydro("LL-BRSSS", tc["eta_s"], tc["R_pi"], tc["tau_pipi_over_taupi"])
    m_gal = build("KLTC-MWGPK:w2345:a3", 15)
    m_rsh = build("KLTC-phys", 3)
    p_rsh = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), m_rsh.init(jax.random.PRNGKey(0)))

    for lab, m_obj, p_obj, use_bdf in [
        ("DNMR (RTA)", build("DNMR", 1), {}, False),
        ("aHydro (RS)", build("aHydro", 1), {}, False),
        ("RSH (n=3)", m_rsh, p_rsh, False),
        ("LL-DNMR", m_dnmr_ll, {}, False),
        ("LL-BRSSS", m_brsss_ll, {}, False),
        ("MW-Galerkin (BDF)", m_gal, p_gal, True),
    ]:
        if use_bdf:
            ev_raw = eval_ode_bdf(m_obj, p_obj, sets)
            ev = {sp: dict(rmse_chi=ev_raw[sp]["rmse_chi"], div_frac=ev_raw[sp]["frac_diverged"],
                           bv_frac=ev_raw[sp]["frac_bound_viol"], bv_exc=ev_raw[sp]["max_bound_exc"])
                  for sp in ("test_bjorken", "test_gubser", "test_synthetic")}
        else:
            ev = eval_with_bounds(m_obj, p_obj, sets)
        results["baselines"][lab] = ev
        print(
            f"  [Base {lab:18s}] Bj={ev['test_bjorken']['rmse_chi']*1e3:5.2f} (bv={ev['test_bjorken']['bv_frac']*100:4.1f}%) "
            f"Gub={ev['test_gubser']['rmse_chi']*1e3:5.2f} (bv={ev['test_gubser']['bv_frac']*100:4.1f}%) "
            f"Rnd={ev['test_synthetic']['rmse_chi']*1e3:5.2f} (bv={ev['test_synthetic']['bv_frac']*100:4.1f}%)",
            flush=True,
        )

    # 2. Learned architectures (3 seeds each, Bjorken-only training)
    arch_list = [
        ("MLC", 3, "Learned closure (MLC, n=3)"),
        ("KLTC-phys-lin", 3, "Minimal diagonal ODE (n=3)"),
        ("KLTC-C-lin", 5, "Linear K, learned kin. (n=5)"),
        ("KLTC-C-sym", 5, "Sym. PSD K, learned kin. (n=5)"),
        ("KLTC-C-sym-fixcW", 5, "Sym. PSD K, exact kin. (n=5)"),
        ("KLTC-C", 5, "Nonlinear collision net (n=5)"),
        ("KLTC-MW:w2345:a3", 15, "MW (k=2-5, unconstrained)"),
        ("KLTC-MWGPK:w2345:a3", 15, "MW Gram-PSD, exact kin. (MWGPK)"),
        ("KLTC-MWGPCK:w2345:a3", 15, "MW Gram-PSD + scalar chem. (MWGPCK)"),
        ("KLTC-MWGPMK:w2345:a3", 15, "MW Gram-PSD + mode chem. (MWGPMK)"),
    ]
    for mname, n, label in arch_list:
        seed_runs = []
        for s_idx in range(3):
            m_tr, p_tr = train_model(mname, n, seed=s_idx, epochs=2500)
            ev = eval_with_bounds(m_tr, p_tr, sets)
            kb = analyze_complete_jacobian(m_tr, p_tr)
            p4 = p4_leakage(m_tr, p_tr)
            n_params = int(sum(int(np.asarray(v).size) for v in jax.tree_util.tree_leaves(p_tr)))
            seed_runs.append(dict(seed=s_idx, n_params=n_params, eval=ev, kubo=kb, p4_leak=p4))
        bj = [r["eval"]["test_bjorken"]["rmse_chi"] for r in seed_runs]
        gb = [r["eval"]["test_gubser"]["rmse_chi"] for r in seed_runs]
        rn = [r["eval"]["test_synthetic"]["rmse_chi"] for r in seed_runs]
        div_max = max(max(r["eval"][sp]["div_frac"] for sp in ("test_bjorken", "test_gubser", "test_synthetic")) for r in seed_runs)
        bv_bj = float(np.mean([r["eval"]["test_bjorken"]["bv_frac"] for r in seed_runs]))
        bv_gb = float(np.mean([r["eval"]["test_gubser"]["bv_frac"] for r in seed_runs]))
        bv_rn = float(np.mean([r["eval"]["test_synthetic"]["bv_frac"] for r in seed_runs]))
        n_conv = sum(1 for r in seed_runs if r["kubo"]["convergent"])
        eta_inf = [r["kubo"]["eta_inf"] for r in seed_runs if r["kubo"]["convergent"]]
        rat_inf = [r["kubo"]["ratio_inf"] for r in seed_runs if r["kubo"]["convergent"]]
        g_min = float(min(r["kubo"]["G_min_rel"] for r in seed_runs))
        p4_max = float(max(r["p4_leak"] for r in seed_runs))
        results["learned"][f"{mname}_n{n}"] = dict(
            label=label,
            n_params=seed_runs[0]["n_params"],
            bj=[float(np.nanmean(bj)), float(np.nanstd(bj))],
            gub=[float(np.nanmean(gb)), float(np.nanstd(gb))],
            rnd=[float(np.nanmean(rn)), float(np.nanstd(rn))],
            div_max=div_max,
            bv=[bv_bj, bv_gb, bv_rn],
            n_convergent=n_conv,
            eta_inf=([float(np.mean(eta_inf)), float(np.std(eta_inf))] if n_conv == len(seed_runs) else None),
            ratio_inf=([float(np.mean(rat_inf)), float(np.std(rat_inf))] if n_conv == len(seed_runs) else None),
            min_re_active=[r["kubo"]["min_re_active"] for r in seed_runs],
            G_min_rel=g_min,
            p4_leak_max=p4_max,
            per_seed=seed_runs,
        )
        r = results["learned"][f"{mname}_n{n}"]
        kubo_str = (
            f"eta={r['eta_inf'][0]:.3f}({r['eta_inf'][1]:.3f}) rat={r['ratio_inf'][0]:.2f}({r['ratio_inf'][1]:.2f})"
            if r["ratio_inf"] is not None
            else f"DIVERGES (conv={n_conv}/3, min_re={[round(x,4) for x in r['min_re_active']]})"
        )
        print(
            f"  [Learn {mname:20s}] Bj={r['bj'][0]*1e3:5.2f}({r['bj'][1]*1e3:.2f}) "
            f"Gub={r['gub'][0]*1e3:5.2f}({r['gub'][1]*1e3:.2f}) "
            f"Rnd={r['rnd'][0]*1e3:5.2f}({r['rnd'][1]*1e3:.2f}) | "
            f"{kubo_str} | P4={p4_max:.3f} | bv={[round(x*100,1) for x in r['bv']]} [{time.time()-t0:.1f}s]",
            flush=True,
        )
    return results


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    t_all = time.time()
    print("=== NPB Audit Part 4b: Positivity-Preserving Eq.(27) & Pure Elastic (chem=0) Benchmarks ===", flush=True)

    # Generate/load datasets BEFORE importing JAX so worker pools fork/spawn cleanly
    sets_pos, diag_pos = build_or_load_dataset("poschem", "results/dataset_llqcd_poschem.npz", 64, 16, 32, seed=42)
    sets_el, diag_el = build_or_load_dataset("elastic", "results/dataset_llqcd_elastic.npz", 64, 16, 32, seed=43)

    p3ab = json.load(open("results/npb_audit_part3ab.json"))
    tc = p3ab["major7a_transport_coeffs"]["g40_c1"]
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    p_gal = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in pickle.load(open("results/mw_galerkin_params.pkl", "rb")).items()}

    res_pos = run_benchmark("poschem", sets_pos, diag_pos, tc, p_gal)
    res_el = run_benchmark("elastic", sets_el, diag_el, tc, p_gal)

    out = dict(poschem=res_pos, elastic=res_el)
    with open("results/npb_audit_part4b.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nSaved results/npb_audit_part4b.json ({time.time()-t_all:.1f}s)", flush=True)
