"""NPB Major Revision Audit Part 3c: Fine-Grid Refinement Stability Audit (56x24, qmax=40 vs 40x16, qmax=30).
Single-threaded BLAS per worker eliminates OpenBLAS thread contention (8-38x speedup on Windows).
Reuses exact paired coarse trajectories from dataset_llqcd.npz where available."""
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
from lnnqgp.data import load_all, _grid
from lnnqgp.data_llqcd import ETA_S_LL, make_solver, _jobs
from lnnqgp.flows import bjorken, gubser, synthetic


def _solve_fine(job):
    kind, T0, xi0, seed = job
    Lq_f = make_solver(nq=56, nu=24, qmax=40.0, chem=1.0)
    if kind == "bjorken":
        flow = bjorken(1.0, np.e**4)
    elif kind == "gubser":
        flow = gubser(-2.0, 2.0)
    else:
        flow = synthetic(np.random.default_rng(seed), s1=4.0)
    s, half = _grid(flow.s0, flow.s1)
    try:
        sol = Lq_f.solve(flow, T0, xi0, s, dense_jac=True, mw=True)
    except Exception:
        return None
    if not np.all(np.isfinite(sol["chi"])) or sol["chi"].min() < -0.25 or sol["chi"].max() > 0.5:
        return None
    a, ath, asg = flow.rates_s(half)
    return dict(
        chi=sol["chi"], lneps=sol["lneps"], a=a, ath=ath, asg=asg,
        T0=T0, xi0=xi0, g0=sol["g"][1:7, 0] / 10.0, mw0=sol["mw"][0],
    )


def _solve_coarse(job):
    kind, T0, xi0, seed = job
    Lq_c = make_solver(nq=40, nu=16, qmax=30.0, chem=1.0)
    if kind == "bjorken":
        flow = bjorken(1.0, np.e**4)
    elif kind == "gubser":
        flow = gubser(-2.0, 2.0)
    else:
        flow = synthetic(np.random.default_rng(seed), s1=4.0)
    s, half = _grid(flow.s0, flow.s1)
    try:
        sol = Lq_c.solve(flow, T0, xi0, s, dense_jac=True, mw=True)
    except Exception:
        return None
    if not np.all(np.isfinite(sol["chi"])) or sol["chi"].min() < -0.25 or sol["chi"].max() > 0.5:
        return None
    a, ath, asg = flow.rates_s(half)
    return dict(
        chi=sol["chi"], lneps=sol["lneps"], a=a, ath=ath, asg=asg,
        T0=T0, xi0=xi0, g0=sol["g"][1:7, 0] / 10.0, mw0=sol["mw"][0],
    )


def train_fast(model_name, n, tr_b, va_b, seed=0, epochs=2000, lr=3e-3, batch_size=24):
    import jax
    import jax.numpy as jnp
    import optax
    from lnnqgp.models import build, simulate

    model = build(model_name, n)
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), model.init(jax.random.PRNGKey(seed)))
    tr = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in tr_b.items()}
    va = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in va_b.items()}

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


def kubo_from_kmat(model, params):
    K = np.asarray(model.kmat(params), dtype=np.float64)
    c = np.asarray(model.source(params), dtype=np.float64)
    e0 = np.zeros(model.n); e0[0] = 1.0
    K_reg = K + 1e-12 * np.eye(model.n)
    v1 = np.linalg.solve(K_reg, c)
    v2 = np.linalg.solve(K_reg, v1)
    I0_n = float(e0 @ v1)
    I1_n = float(e0 @ v2)
    return dict(eta_s=float(-2.5 * ETA_S_LL * I0_n), ratio=float(-2.0 * I1_n / (I0_n**2)))


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    t0 = time.time()
    print("=== Major #7c: Fine-Grid Refinement Stability Audit (56x24 vs 40x16) ===", flush=True)

    cache_path = "results/dataset_llqcd_fine56x24_paired.npz"
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        coarse_sets, fine_sets = {}, {}
        for sp in ("train", "val", "test_bjorken", "test_gubser", "test_synthetic"):
            coarse_sets[sp] = {k.split("/")[2]: z[k] for k in z.files if k.startswith(f"coarse/{sp}/")}
            fine_sets[sp] = {k.split("/")[2]: z[k] for k in z.files if k.startswith(f"fine/{sp}/")}
    else:
        # Match exact dataset_llqcd.npz job sequence (seed=3); reuse coarse from dataset_llqcd.npz for non-synthetic!
        ds_c = load_all("results/dataset_llqcd.npz")
        rng = np.random.default_rng(3)
        jobs_all = {
            "train": _jobs("bjorken", 192, rng)[:24],
            "val": _jobs("bjorken", 48, rng)[:8],
            "test_bjorken": _jobs("bjorken", 96, rng)[:12],
            "test_gubser": _jobs("gubser", 96, rng)[:12],
            "test_synthetic": _jobs("synthetic", int(96 * 1.3), rng)[:18],
        }
        n_workers = min(os.cpu_count() or 4, 6)
        coarse_sets, fine_sets = {}, {}
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for sp, jlist in jobs_all.items():
                res_f = list(ex.map(_solve_fine, jlist))
                if sp != "test_synthetic":
                    # Reuse exact coarse trajectories directly from dataset_llqcd.npz!
                    dc = ds_c[sp]
                    paired_c, paired_f = [], []
                    for i, rf in enumerate(res_f):
                        if rf is not None:
                            assert abs(float(dc["T0"][i]) - rf["T0"]) < 1e-10, f"T0 mismatch on {sp} {i}"
                            paired_c.append({k: dc[k][i] for k in ("chi", "lneps", "a", "ath", "asg", "T0", "xi0", "g0", "mw0")})
                            paired_f.append(rf)
                else:
                    res_c = list(ex.map(_solve_coarse, jlist))
                    paired_c, paired_f = [], []
                    for rc, rf in zip(res_c, res_f):
                        if rc is not None and rf is not None:
                            paired_c.append(rc)
                            paired_f.append(rf)
                    paired_c, paired_f = paired_c[:12], paired_f[:12]
                coarse_sets[sp] = {k: np.stack([it[k] for it in paired_c]) for k in paired_c[0]}
                fine_sets[sp] = {k: np.stack([it[k] for it in paired_f]) for k in paired_f[0]}
                diff_chi = np.sqrt(np.mean((fine_sets[sp]["chi"] - coarse_sets[sp]["chi"])**2))
                print(f"    {sp:15s}: n={len(paired_c):2d}, grid diff RMSE(chi)={diff_chi*1e3:.3f}e-3 [{time.time()-t0:.1f}s]", flush=True)
        flat = {}
        for sp in coarse_sets:
            for k, v in coarse_sets[sp].items():
                flat[f"coarse/{sp}/{k}"] = v
            for k, v in fine_sets[sp].items():
                flat[f"fine/{sp}/{k}"] = v
        np.savez_compressed(cache_path, **flat)
        print(f"  Saved {cache_path}", flush=True)

    # Import JAX only AFTER worker pool closes
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from lnnqgp.models import build
    from npb_audit_part3ab import build_ll_hydro, eval_model_on_splits, eval_ode_bdf

    p3ab = json.load(open("results/npb_audit_part3ab.json"))
    tc = p3ab["major7a_transport_coeffs"]["g40_c1"]
    m_dnmr_ll = build_ll_hydro("LL-DNMR", tc["eta_s"], tc["R_pi"], tc["tau_pipi_over_taupi"])
    m_gal = build("KLTC-MWGPK:w2345:a3", 15)
    p_gal = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in pickle.load(open("results/mw_galerkin_params.pkl", "rb")).items()}

    grid_diff = {}
    for sp in ("test_bjorken", "test_gubser", "test_synthetic"):
        dc = float(np.sqrt(np.mean((fine_sets[sp]["chi"] - coarse_sets[sp]["chi"])**2)))
        dl = float(np.sqrt(np.mean((fine_sets[sp]["lneps"] - coarse_sets[sp]["lneps"])**2)))
        grid_diff[sp] = dict(n=int(fine_sets[sp]["chi"].shape[0]), rmse_chi=dc, rmse_lneps=dl)
        print(f"  [Grid diff] {sp:15s}: RMSE_chi={dc*1e3:.3f}e-3, RMSE_lneps={dl*1e3:.3f}e-3", flush=True)

    eval_table = {}
    for label, m_obj, p_obj in [
        ("DNMR", build("DNMR", 1), {}),
        ("LL-DNMR", m_dnmr_ll, {}),
        ("aHydro", build("aHydro", 1), {}),
        ("RSH", build("KLTC-phys", 3), build("KLTC-phys", 3).init(jax.random.PRNGKey(0))),
        ("MW-Galerkin", m_gal, p_gal),
    ]:
        ev_fn = eval_ode_bdf if label == "MW-Galerkin" else eval_model_on_splits
        ec = ev_fn(m_obj, p_obj, coarse_sets)
        ef = ev_fn(m_obj, p_obj, fine_sets)
        eval_table[label] = dict(
            on_40x16={sp: [ec[sp]["rmse_chi"], 0.0] for sp in ec},
            on_56x24={sp: [ef[sp]["rmse_chi"], 0.0] for sp in ef},
        )
        print(f"  [Eval {label:24s}] 40x16: Bj={ec['test_bjorken']['rmse_chi']*1e3:5.2f} Gub={ec['test_gubser']['rmse_chi']*1e3:5.2f} Rnd={ec['test_synthetic']['rmse_chi']*1e3:5.2f} | "
              f"56x24: Bj={ef['test_bjorken']['rmse_chi']*1e3:5.2f} Gub={ef['test_gubser']['rmse_chi']*1e3:5.2f} Rnd={ef['test_synthetic']['rmse_chi']*1e3:5.2f}", flush=True)

    for mtag, n in [
        ("KLTC-C-sym-fixcW", 5),
        ("KLTC-C", 5),
        ("KLTC-MWGPK-w2345-a3", 15),
        ("KLTC-MWGPCK-w2345-a3", 15),
        ("KLTC-MWGPMK-w2345-a3", 15),
    ]:
        jsons = sorted(glob.glob(f"results/runs_llqcd/{mtag}_n{n}_s*.json"))
        if not jsons:
            continue
        meta0 = json.load(open(jsons[0]))
        real_name = re.sub(r"-ns[0-9.]+$", "", meta0["model"])
        m_obj = build(real_name, meta0["n"])
        ec_list, ef_list = [], []
        for jf in jsons:
            p_obj = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), pickle.load(open(jf[:-5] + ".pkl", "rb")))
            ec_list.append(eval_model_on_splits(m_obj, p_obj, coarse_sets))
            ef_list.append(eval_model_on_splits(m_obj, p_obj, fine_sets))
        eval_table[f"{mtag}_n{n}"] = dict(
            on_40x16={sp: [float(np.mean([e[sp]["rmse_chi"] for e in ec_list])), float(np.std([e[sp]["rmse_chi"] for e in ec_list]))]
                      for sp in ("test_bjorken", "test_gubser", "test_synthetic")},
            on_56x24={sp: [float(np.mean([e[sp]["rmse_chi"] for e in ef_list])), float(np.std([e[sp]["rmse_chi"] for e in ef_list]))]
                      for sp in ("test_bjorken", "test_gubser", "test_synthetic")},
        )
        e4, e5 = eval_table[f"{mtag}_n{n}"]["on_40x16"], eval_table[f"{mtag}_n{n}"]["on_56x24"]
        print(f"  [Eval {mtag:24s}] 40x16: Bj={e4['test_bjorken'][0]*1e3:5.2f} Gub={e4['test_gubser'][0]*1e3:5.2f} Rnd={e4['test_synthetic'][0]*1e3:5.2f} | "
              f"56x24: Bj={e5['test_bjorken'][0]*1e3:5.2f} Gub={e5['test_gubser'][0]*1e3:5.2f} Rnd={e5['test_synthetic'][0]*1e3:5.2f}", flush=True)

    retrain_res = {}
    for mname, n in [("KLTC-C-sym-fixcW", 5), ("KLTC-MWGPK:w2345:a3", 15), ("KLTC-MWGPCK:w2345:a3", 15)]:
        for grid_label, tr_d, va_d in [("train_40x16", coarse_sets["train"], coarse_sets["val"]),
                                       ("train_56x24", fine_sets["train"], fine_sets["val"])]:
            kubo_eta, kubo_rat, te_bj, te_gb, te_rn = [], [], [], [], []
            for s_idx in range(3):
                m_tr, p_tr = train_fast(mname, n, tr_d, va_d, seed=s_idx, epochs=2000)
                kb = kubo_from_kmat(m_tr, p_tr)
                ev = eval_model_on_splits(m_tr, p_tr, fine_sets)
                kubo_eta.append(kb["eta_s"]); kubo_rat.append(kb["ratio"])
                te_bj.append(ev["test_bjorken"]["rmse_chi"])
                te_gb.append(ev["test_gubser"]["rmse_chi"])
                te_rn.append(ev["test_synthetic"]["rmse_chi"])
            key = f"{mname}_n{n}|{grid_label}"
            retrain_res[key] = dict(
                eta_s=[float(np.mean(kubo_eta)), float(np.std(kubo_eta))],
                ratio=[float(np.mean(kubo_rat)), float(np.std(kubo_rat))],
                eval_56x24_bj=[float(np.mean(te_bj)), float(np.std(te_bj))],
                eval_56x24_gub=[float(np.mean(te_gb)), float(np.std(te_gb))],
                eval_56x24_rnd=[float(np.mean(te_rn)), float(np.std(te_rn))],
            )
            r = retrain_res[key]
            print(f"  [Retrain {key:36s}] eta/s={r['eta_s'][0]:.4f}({r['eta_s'][1]:.4f}) ratio={r['ratio'][0]:.3f}({r['ratio'][1]:.3f}) "
                  f"| 56x24(x1e-3): Bj={r['eval_56x24_bj'][0]*1e3:.2f} Gub={r['eval_56x24_gub'][0]*1e3:.2f} Rnd={r['eval_56x24_rnd'][0]*1e3:.2f} [{time.time()-t0:.1f}s]", flush=True)

    out = dict(grid_diff=grid_diff, eval_existing_paired=eval_table, retrained_coarse_vs_fine=retrain_res)
    with open("results/npb_audit_part3c.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nSaved results/npb_audit_part3c.json ({time.time()-t0:.1f}s)", flush=True)
