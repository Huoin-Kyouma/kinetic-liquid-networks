"""NPB Report #3 Audit Part 5b:
  - Major #2: Full gluon-number conservation audit on pure elastic Yang-Mills (chem = 0):
      * Train 3 seeds of MWGPCK (unconstrained K_0) vs MWGPCK-cons (exact e_{k=2}^T K_0 = 0 enforced
        structurally in the G_0 metric via P_perp projection);
      * Report K_0 eigenvalues, ||e_{k=2}^T K_0|| / ||K_0||_F, left/right null eigenvector overlaps;
      * Evaluate comoving gluon number N(t) = n(t) exp(int theta dt) along unseen Bjorken, Gubser,
        random flows AND static chemically-perturbed initial states (sigma = theta = 0, r_2(0) != 0);
      * Save N(t)/N(0) traces for diagnostic figure.
  - Major #8: Statistical identifiability & hidden-IC ablation:
      * Verify exact diagonal parameter-scaling invariance of Gauss-Newton variance nabla q^T (J^T J)^+ nabla q
        versus non-invariance of raw singular values s_k;
      * Compute 8-ensemble 80%-subsample bootstrap 95% confidence intervals for eta/s, tau_pi T/(eta/s),
        lambda_min * tau_R, gamma_0, and unseen Gubser/random RMSE for KLTC-C-sym-fixcW, MWGPK, MWGPCK;
      * Hidden-IC ablation: evaluate trained MWGPK/MWGPCK/MWGPMK when initialising all hidden moments
        purely from macroscopic RS matching to chi(0) alone versus exact microscopic mw0, on both RS
        and non-RS/chemically-imbalanced test sets.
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
from scipy.linalg import eig, eigh
from scipy.special import zeta

import jax
import jax.numpy as jnp
import optax

from lnnqgp.data import load_all, _grid
from lnnqgp.data_llqcd import ETA_S_LL, XI_COLL, make_solver
from lnnqgp.flows import Flow
from lnnqgp.models import Model, build, simulate
from lnnqgp.multiweight import be_gram, be_gram_chem, kin_matrix, rs_table, moments_from_f
from npb_audit_part4a_kubo_stability import analyze_complete_jacobian

DS = 0.04


def build_mwgpck_conserved(weights=(2, 3, 4, 5), n_ang=3, chem_gate="scalar"):
    """Exact copy of KLTC-MWGPCK with structural gluon-number conservation e_{k=2}^T K_0 = 0
    enforced in the G_0-metric:
        K_0 = G_0^{1/2} P_perp L_0 L_0^T P_perp G_0^{-1/2},
    where P_perp = I - v_hat v_hat^T with v_hat = G_0^{1/2} e_{k=2} / ||G_0^{1/2} e_{k=2}||.
    Then e_{k=2}^T K_0 = 0 identically while K_0 remains Onsager-symmetric PSD in the G_0 inner product!"""
    assert 2 in weights and 3 in weights
    others = [k for k in weights if k != 3]
    blocks = [(3, 0, False)]
    idx = n_ang
    for k in others:
        blocks.append((k, idx, True))
        idx += 1 + n_ang
    N = idx
    MW_STORED = (2, 3, 4, 5)
    Ms = {k: kin_matrix(k, n_ang + 2) for k in weights}
    tabs = {k: jnp.asarray(rs_table(k), dtype=jnp.float64) for k in weights}
    pos = {}
    for k, st, hr in blocks:
        a = st + (1 if hr else 0)
        if hr:
            pos[(k, 0)] = st
        for j in range(n_ang):
            pos[(k, 2 * (j + 1))] = a + j
    harmonics = sorted({l for (_, l) in pos})
    groups = {l: [pos[(k, l)] for k in weights if (k, l) in pos] for l in harmonics}
    r_ids = jnp.asarray(groups[0], dtype=jnp.int32)
    n_r = len(groups[0])
    kin_fixed = {k: (jnp.asarray(Ms[k][1:n_ang + 1, 0] / 10, dtype=jnp.float64),
                     jnp.asarray(Ms[k][1:n_ang + 1, 1:n_ang + 1], dtype=jnp.float64))
                 for k in weights}
    trils = {l: jnp.tril(jnp.ones((len(ids), len(ids)), dtype=jnp.float64)) for l, ids in groups.items()}
    _, Gh, Gih, _ = be_gram(weights)
    _, G0h, G0ih = be_gram_chem(weights)
    # Build exact G0-orthogonal projector P_perp annihilating G0^{1/2} e_{k=2}
    idx_k2 = others.index(2)
    e_k2 = np.zeros(n_r, dtype=np.float64); e_k2[idx_k2] = 1.0
    v_n = G0h @ e_k2
    v_n = v_n / np.linalg.norm(v_n)
    P_perp = jnp.asarray(np.eye(n_r) - np.outer(v_n, v_n), dtype=jnp.float64)

    gram_mats = {}
    for l in groups:
        gram_mats[l] = (jnp.asarray(G0h, dtype=jnp.float64), jnp.asarray(G0ih, dtype=jnp.float64)) if l == 0 \
            else (jnp.asarray(Gh, dtype=jnp.float64), jnp.asarray(Gih, dtype=jnp.float64))

    def init(key):
        p = {}
        for l, ids in groups.items():
            p[f"L{l}"] = jnp.eye(len(ids), dtype=jnp.float64)
            if l > 0:
                if chem_gate == "scalar":
                    p[f"vg{l}"] = jnp.zeros((n_r,), dtype=jnp.float64)
                else:
                    p[f"Vg{l}"] = jnp.zeros((len(ids), n_r), dtype=jnp.float64)
        return p

    def kmat(p):
        K = jnp.zeros((N, N), dtype=jnp.float64)
        for l, ids in groups.items():
            ix = jnp.asarray(ids)
            Lm = p[f"L{l}"] * trils[l]
            if l == 0:
                Lm = P_perp @ Lm
            Gh_l, Gih_l = gram_mats[l]
            Kl = Gh_l @ (Lm @ Lm.T) @ Gih_l
            K = K.at[ix[:, None], ix[None, :]].set(Kl)
        return K

    def apply_coll(p, h):
        r = h[:, r_ids]
        out = jnp.zeros_like(h)
        for l, ids in groups.items():
            ix = jnp.asarray(ids)
            x = h[:, ix]
            Lm = p[f"L{l}"] * trils[l]
            if l == 0:
                Lm = P_perp @ Lm
            Gh_l, Gih_l = gram_mats[l]
            u = (x @ Gih_l.T) @ Lm
            if l > 0:
                if chem_gate == "scalar":
                    sc = jnp.exp(3.0 * jnp.tanh((r @ p[f"vg{l}"]) / 3.0))[:, None]
                else:
                    sc = jnp.exp(3.0 * jnp.tanh((r @ p[f"Vg{l}"].T) / 3.0))
                u = u * sc
            y = (u @ Lm.T) @ Gh_l.T
            out = out.at[:, ix].set(y)
        return out

    def init_state(p, x):
        parts = [x[:, MW_STORED.index(3), 1:1 + n_ang]]
        for k in others:
            parts.append(x[:, MW_STORED.index(k), :1 + n_ang])
        return jnp.concatenate(parts, 1)

    def dh(p, h, sig, th, tauR):
        chi = h[:, 0]
        outs = []
        for k, st, hr in blocks:
            M = Ms[k]
            a = st + (1 if hr else 0)
            g = h[:, a:a + n_ang]
            close = M[n_ang, n_ang + 1] * jnp.interp(g[:, 0], tabs[k][:, 0], tabs[k][:, n_ang])
            ck, Wk = kin_fixed[k]
            drive = ck + g @ Wk.T - 10 * M[0, 1] * g[:, :1] * g
            drive = drive.at[:, n_ang - 1].add(close)
            if hr:
                outs.append((10 * M[0, 1] * g[:, 0] + 0.5 * (k + 1) * chi)[:, None])
            outs.append(drive)
        fs = sig[:, None] * jnp.concatenate(outs, 1)
        return fs - apply_coll(p, h) / tauR[:, None]

    def source(p):
        outs = []
        for k, st, hr in blocks:
            if hr:
                outs.append(jnp.zeros((1,), dtype=jnp.float64))
            outs.append(kin_fixed[k][0])
        return jnp.concatenate(outs, 0)

    m = Model("KLTC-MWGPCK-cons", N, init, init_state, dh=dh, reg=lambda p: 0.0, use_mw=True)
    m.kmat = kmat
    m.source = source
    m.tmap = [(st if j == 0 and hr else (st + (1 if hr else 0) + j - (1 if hr else 0)),
               MW_STORED.index(k), j if hr else j + 1)
              for k, st, hr in blocks for j in range(n_ang + (1 if hr else 0))]
    return m


def train_one(model, sets, seed=0, epochs=2500, lr=3e-3, batch_size=32, sub_idx=None):
    p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), model.init(jax.random.PRNGKey(seed)))
    tr_raw = sets["train"]
    if sub_idx is not None:
        n_tot = tr_raw["chi"].shape[0]
        tr_raw = {k: (v[sub_idx] if v.ndim >= 1 and v.shape[0] == n_tot else v) for k, v in tr_raw.items()}
    tr = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in tr_raw.items()}
    va = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in sets["val"].items()}

    def loss_fn(params, b):
        cp, lp = simulate(model, params, b, ETA_S_LL)
        return jnp.mean((cp - b["chi"])**2) / 0.01 + jnp.mean((lp - b["lneps"])**2) * 0.1 + model.reg(params)

    sched = optax.cosine_decay_schedule(lr, epochs, alpha=0.02)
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
    rng = np.random.default_rng(seed)
    ntr = tr["chi"].shape[0]
    bs = min(batch_size, ntr)
    best, best_p = float("inf"), p
    for ep in range(epochs):
        idx = rng.choice(ntr, bs, replace=False)
        p, st = step(p, st, {k: v[idx] for k, v in tr.items()})
        if ep % 50 == 0 or ep == epochs - 1:
            vl = float(val_fn(p, va))
            if np.isfinite(vl) and vl < best:
                best, best_p = vl, p
    return jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x), dtype=jnp.float64), best_p)


def comoving_number_ratio(r2_arr, lneps_arr, ath_half):
    """N(s)/N(0) = exp(r2(s) - r2(0) + 3/4*(lneps(s) - lneps(0)) + int_0^s ath(s') ds')."""
    int_th = np.zeros_like(r2_arr)
    for k in range(1, r2_arr.shape[1]):
        int_th[:, k] = int_th[:, k - 1] + (DS / 6.0) * (ath_half[:, 2*k - 2] + 4.0*ath_half[:, 2*k - 1] + ath_half[:, 2*k])
    ln_ratio = (r2_arr - r2_arr[:, :1]) + 0.75 * (lneps_arr - lneps_arr[:, :1]) + int_th
    return np.exp(ln_ratio)


def run_major2_conservation():
    print("\n=== MAJOR #2: Gluon-Number Conservation Audit (MWGPCK vs MWGPCK-cons on Pure Elastic) ===", flush=True)
    t0 = time.time()
    z = np.load("results/dataset_llqcd_elastic.npz", allow_pickle=False)
    sets_el = {sp: {k.split("/")[1]: z[k] for k in z.files if k.startswith(f"{sp}/")}
               for sp in ("train", "val", "test_bjorken", "test_gubser", "test_synthetic")}

    # Build static chemically-perturbed test set (sigma=theta=0, chi=0, isotropic f = alpha * f_BE(q/T_s))
    Lq_el = make_solver(40, 16, 30.0, chem=0.0)
    s_st, half_st = _grid(0.0, 6.0)
    fl_st = Flow(name="static", s0=0.0, s1=6.0, a=lambda s: np.ones_like(s),
                 theta=lambda s: np.zeros_like(s), sigma=lambda s: np.zeros_like(s))
    a_st, ath_st, asg_st = fl_st.rates_s(half_st)
    # Construct 6 isotropic chemically-perturbed states with fugacity A in {0.5, 0.65, 0.8, 1.15, 1.3, 1.5}
    # rescaled in momentum scale S0 so eps = 1 (Landau T = 1), giving non-zero r_2(0) != 0 and chi(0) = 0
    st_list = []
    for A_fug in (0.50, 0.65, 0.80, 1.15, 1.30, 1.50):
        f_iso = (A_fug / np.expm1(Lq_el.q))[:, None] * np.ones((1, Lq_el.nu))
        eps0, _, _, _ = Lq_el.moments(f_iso, 1.0)
        lnS0 = 0.25 * np.log(1.0 / eps0)
        sol = Lq_el.solve(fl_st, 1.0, 0.0, s_st, dense_jac=True, mw=True, f0=f_iso, lnS0=lnS0)
        st_list.append(dict(
            A_fug=A_fug, chi=sol["chi"], lneps=sol["lneps"], a=a_st, ath=ath_st, asg=asg_st,
            mw0=sol["mw"][0], r2_true=sol["mw"][:, 0, 0], n_true=sol["n"],
        ))
    static_batch = {
        k: jnp.asarray(np.stack([it[k] for it in st_list]), dtype=jnp.float64)
        for k in ("chi", "lneps", "a", "ath", "asg", "mw0")
    }
    true_st_n_drift = float(max(np.max(np.abs(it["n_true"] / it["n_true"][0] - 1.0)) for it in st_list))
    print(f"  Exact LLQCD(chem=0) static chemically-perturbed N(t) drift: {true_st_n_drift:.2e}", flush=True)

    G0, G0h, G0ih = be_gram_chem((2, 3, 4, 5))
    e_n = np.array([1.0, 0.0, 0.0])
    r_theory = G0 @ e_n; r_theory /= np.linalg.norm(r_theory)

    m_free = build("KLTC-MWGPCK:w2345:a3", 15)
    m_cons = build_mwgpck_conserved((2, 3, 4, 5), 3, chem_gate="scalar")
    l0_ix = [t[0] for t in m_free.tmap if t[2] == 0]  # [k=2, 4, 5] -> first is r_2

    res = dict(exact_static_n_drift=true_st_n_drift, models={})
    for label, model in [("MWGPCK", m_free), ("MWGPCK-cons", m_cons)]:
        seed_info = []
        traces_s0 = {}
        for s_idx in range(3):
            p = train_one(model, sets_el, seed=s_idx, epochs=2500)
            K_full = np.asarray(model.kmat(p), dtype=np.float64)
            K0 = K_full[np.ix_(l0_ix, l0_ix)]
            S0 = G0ih @ K0 @ G0h
            ev0, V0 = eigh(0.5 * (S0 + S0.T))
            u_L = G0ih @ V0[:, 0]; u_L /= np.linalg.norm(u_L)
            u_R = G0h @ V0[:, 0]; u_R /= np.linalg.norm(u_R)
            row_norm = float(np.linalg.norm(e_n @ K0) / max(np.linalg.norm(K0), 1e-30))
            ov_L = float(abs(np.dot(u_L, e_n)))
            ov_R = float(abs(np.dot(u_R, r_theory)))
            kb = analyze_complete_jacobian(model, p)

            # Evaluate RMSE & comoving N(t)/N(0) drift on Bjorken, Gubser, random, and static chem
            ev_splits = {}
            for sp in ("test_bjorken", "test_gubser", "test_synthetic"):
                b = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in sets_el[sp].items()}
                cp, lp, hp = simulate(model, p, b, ETA_S_LL, return_h=True)
                rmse = float(np.sqrt(np.mean((np.asarray(cp) - np.asarray(b["chi"]))**2)))
                N_rat = comoving_number_ratio(np.asarray(hp[:, :, l0_ix[0]]), np.asarray(lp), sets_el[sp]["ath"])
                drift = np.max(np.abs(N_rat - 1.0), axis=1)
                ev_splits[sp] = dict(rmse_chi=rmse, n_drift_med=float(np.median(drift)),
                                     n_drift_mean=float(np.mean(drift)), n_drift_max=float(np.max(drift)))
                if s_idx == 0 and sp == "test_gubser":
                    traces_s0["gubser_s"] = (DS * np.arange(N_rat.shape[1]) - 2.0).tolist()
                    traces_s0["gubser_N_ratio"] = N_rat[:8].tolist()

            # Static chemically perturbed test
            cp_st, lp_st, hp_st = simulate(model, p, static_batch, ETA_S_LL, return_h=True)
            N_st = comoving_number_ratio(np.asarray(hp_st[:, :, l0_ix[0]]), np.asarray(lp_st),
                                         np.asarray(static_batch["ath"]))
            st_drift = np.max(np.abs(N_st - 1.0), axis=1)
            st_chi_max = float(np.max(np.abs(np.asarray(cp_st))))
            if s_idx == 0:
                traces_s0["static_t"] = (DS * np.arange(N_st.shape[1])).tolist()
                traces_s0["static_N_ratio"] = N_st.tolist()
                traces_s0["static_A_fug"] = [it["A_fug"] for it in st_list]

            seed_info.append(dict(
                seed=s_idx, k0_eigs=ev0.tolist(),
                e2_K0_rel_norm=row_norm, left_overlap_e2=ov_L, right_overlap_G0e2=ov_R,
                u_L=u_L.tolist(), u_R=u_R.tolist(),
                eta_inf=kb["eta_inf"], ratio_inf=kb["ratio_inf"],
                splits=ev_splits,
                static_n_drift_mean=float(np.mean(st_drift)), static_n_drift_max=float(np.max(st_drift)),
                static_chi_max=st_chi_max,
            ))

        agg = dict(
            bj=[float(np.mean([r["splits"]["test_bjorken"]["rmse_chi"] for r in seed_info])),
                float(np.std([r["splits"]["test_bjorken"]["rmse_chi"] for r in seed_info]))],
            gub=[float(np.mean([r["splits"]["test_gubser"]["rmse_chi"] for r in seed_info])),
                 float(np.std([r["splits"]["test_gubser"]["rmse_chi"] for r in seed_info]))],
            rnd=[float(np.mean([r["splits"]["test_synthetic"]["rmse_chi"] for r in seed_info])),
                 float(np.std([r["splits"]["test_synthetic"]["rmse_chi"] for r in seed_info]))],
            eta=[float(np.mean([r["eta_inf"] for r in seed_info])),
                 float(np.std([r["eta_inf"] for r in seed_info]))],
            ratio=[float(np.mean([r["ratio_inf"] for r in seed_info])),
                   float(np.std([r["ratio_inf"] for r in seed_info]))],
            e2_K0_rel_norm=[float(np.mean([r["e2_K0_rel_norm"] for r in seed_info])),
                            float(np.std([r["e2_K0_rel_norm"] for r in seed_info]))],
            left_overlap=[float(np.mean([r["left_overlap_e2"] for r in seed_info])),
                          float(np.std([r["left_overlap_e2"] for r in seed_info]))],
            right_overlap=[float(np.mean([r["right_overlap_G0e2"] for r in seed_info])),
                           float(np.std([r["right_overlap_G0e2"] for r in seed_info]))],
            gub_n_drift_med=float(np.mean([r["splits"]["test_gubser"]["n_drift_med"] for r in seed_info])),
            gub_n_drift_max=float(np.max([r["splits"]["test_gubser"]["n_drift_max"] for r in seed_info])),
            static_n_drift_max=float(np.max([r["static_n_drift_max"] for r in seed_info])),
            per_seed=seed_info,
            traces_s0=traces_s0,
        )
        res["models"][label] = agg
        print(
            f"  [{label:12s}] Bj={agg['bj'][0]*1e3:5.2f}({agg['bj'][1]*1e3:.2f}) "
            f"Gub={agg['gub'][0]*1e3:5.2f}({agg['gub'][1]*1e3:.2f}) Rnd={agg['rnd'][0]*1e3:5.2f}({agg['rnd'][1]*1e3:.2f}) | "
            f"eta={agg['eta'][0]:.3f} rat={agg['ratio'][0]:.2f} | "
            f"||e2^T K0||/||K0||={agg['e2_K0_rel_norm'][0]:.3e} | <uL,e2>={agg['left_overlap'][0]:.3f} <uR,G0e2>={agg['right_overlap'][0]:.3f} | "
            f"Gub dN/N med={agg['gub_n_drift_med']*100:.2f}% max={agg['gub_n_drift_max']*100:.2f}% | "
            f"Static dN/N max={agg['static_n_drift_max']*100:.2f}% [{time.time()-t0:.1f}s]",
            flush=True,
        )
    return res


def run_major8_stats_and_hidden_ic():
    print("\n=== MAJOR #8: Statistical Identifiability (Bootstrap CIs, Scaling) & Hidden-IC Ablation ===", flush=True)
    t0 = time.time()
    ds = load_all("results/dataset_llqcd.npz")

    # 8a. Parameter-scaling invariance check of Gauss-Newton variance nabla q^T (J^T J)^+ nabla q
    # using trained KLTC-C-sym-fixcW (n=5) on 24 Bjorken trajectories
    from npb_audit_part2 import pack_independent, unpack_independent
    jf = "results/runs_llqcd/KLTC-C-sym-fixcW_n5_s0.json"
    m5 = build("KLTC-C-sym-fixcW", 5)
    p5 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), pickle.load(open(jf[:-5] + ".pkl", "rb")))
    th0, specs = pack_independent(p5)
    b24 = {k: jnp.asarray(v[:24], dtype=jnp.float64) for k, v in ds["train"].items()}
    N_pts = b24["chi"].size
    e0 = jnp.zeros(5, dtype=jnp.float64).at[0].set(1.0)

    def resid_fn(th):
        pp = unpack_independent(th, specs)
        cp, lp = simulate(m5, pp, b24, ETA_S_LL)
        return jnp.concatenate([(cp - b24["chi"]).ravel() / jnp.sqrt(0.01 * N_pts),
                                (lp - b24["lneps"]).ravel() * jnp.sqrt(0.1 / N_pts)])

    def kubo_fn(th):
        pp = unpack_independent(th, specs)
        K = m5.kmat(pp) + 1e-12 * jnp.eye(5, dtype=jnp.float64)
        c = m5.source(pp)
        v1 = jnp.linalg.solve(K, c); v2 = jnp.linalg.solve(K, v1)
        I0 = jnp.dot(e0, v1); I1 = jnp.dot(e0, v2)
        return -2.5 * ETA_S_LL * I0, -2.0 * I1 / (I0**2)

    J = np.asarray(jax.jit(jax.jacfwd(resid_fn))(th0), dtype=jnp.float64)
    g_eta = np.asarray(jax.grad(lambda th: kubo_fn(th)[0])(th0), dtype=jnp.float64)
    g_rat = np.asarray(jax.grad(lambda th: kubo_fn(th)[1])(th0), dtype=jnp.float64)
    _, sv_orig, Vt_orig = np.linalg.svd(J, full_matrices=False)
    gn_eta_orig = float(np.sqrt(np.sum(((Vt_orig @ g_eta) / sv_orig)**2)))
    gn_rat_orig = float(np.sqrt(np.sum(((Vt_orig @ g_rat) / sv_orig)**2)))

    # Apply random positive diagonal rescaling spanning 2 orders of magnitude
    rng_sc = np.random.default_rng(7)
    D = np.exp(rng_sc.uniform(-2.3, 2.3, size=len(th0)))  # ~[0.1, 10]
    J_sc = J / D[None, :]
    g_eta_sc = g_eta / D
    g_rat_sc = g_rat / D
    _, sv_sc, Vt_sc = np.linalg.svd(J_sc, full_matrices=False)
    gn_eta_sc = float(np.sqrt(np.sum(((Vt_sc @ g_eta_sc) / sv_sc)**2)))
    gn_rat_sc = float(np.sqrt(np.sum(((Vt_sc @ g_rat_sc) / sv_sc)**2)))
    scaling_audit = dict(
        cond_orig=float(sv_orig[0] / sv_orig[-1]),
        cond_rescaled=float(sv_sc[0] / sv_sc[-1]),
        gn_eta_orig=gn_eta_orig, gn_eta_rescaled=gn_eta_sc,
        rel_diff_gn_eta=float(abs(gn_eta_sc - gn_eta_orig) / gn_eta_orig),
        gn_rat_orig=gn_rat_orig, gn_rat_rescaled=gn_rat_sc,
        rel_diff_gn_rat=float(abs(gn_rat_sc - gn_rat_orig) / gn_rat_orig),
    )
    print(
        f"  [Scaling check] cond: {scaling_audit['cond_orig']:.1f} -> {scaling_audit['cond_rescaled']:.1f}, "
        f"but GN std invariant to {scaling_audit['rel_diff_gn_eta']:.2e} (eta/s), {scaling_audit['rel_diff_gn_rat']:.2e} (ratio)",
        flush=True,
    )

    # 8b. 8-ensemble 80%-subsample bootstrap CIs for KLTC-C-sym-fixcW (n=5), MWGPK, MWGPCK
    # (64-batch training for 2000 epochs on 154 of 192 Bjorken trajectories -> ~8s/run)
    boot_res = {}
    n_tot = ds["train"]["chi"].shape[0]
    n_boot = 8
    for tag, mname, n in [
        ("KLTC-C-sym-fixcW_n5", "KLTC-C-sym-fixcW", 5),
        ("MWGPK_n15", "KLTC-MWGPK:w2345:a3", 15),
        ("MWGPCK_n15", "KLTC-MWGPCK:w2345:a3", 15),
    ]:
        m = build(mname, n)
        runs = []
        for b_idx in range(n_boot):
            rng_b = np.random.default_rng(2000 + b_idx)
            sub_idx = rng_b.choice(n_tot, int(round(0.8 * n_tot)), replace=False)
            p = train_one(m, ds, seed=b_idx, epochs=2000, batch_size=64, sub_idx=sub_idx)
            kb = analyze_complete_jacobian(m, p)
            # Extract gamma0 and lam_min_active directly from K_eff
            K_eq = np.asarray(m.kmat(p), dtype=jnp.float64)
            c_eq = np.asarray(m.source(p), dtype=jnp.float64)
            gamma0 = float((K_eq @ c_eq)[0] / c_eq[0])
            bg = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in ds["test_gubser"].items()}
            br = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in ds["test_synthetic"].items()}
            gub_e = float(np.sqrt(np.mean((np.asarray(simulate(m, p, bg, ETA_S_LL)[0]) - np.asarray(bg["chi"]))**2)))
            rnd_e = float(np.sqrt(np.mean((np.asarray(simulate(m, p, br, ETA_S_LL)[0]) - np.asarray(br["chi"]))**2)))
            runs.append(dict(eta_s=kb["eta_inf"], ratio=kb["ratio_inf"], lam_min=kb["min_re_active"],
                             gamma0=gamma0, gub=gub_e, rnd=rnd_e))
        def summarize(vals):
            arr = np.array(vals, dtype=np.float64)
            return dict(mean=float(np.mean(arr)), std=float(np.std(arr, ddof=1)),
                        ci95=[float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))])
        boot_res[tag] = {k: summarize([r[k] for r in runs]) for k in ("eta_s", "ratio", "lam_min", "gamma0", "gub", "rnd")}
        br_s = boot_res[tag]
        print(
            f"  [8x80% Boot {tag:20s}] eta/s={br_s['eta_s']['mean']:.4f}+-{br_s['eta_s']['std']:.4f} "
            f"CI=[{br_s['eta_s']['ci95'][0]:.4f},{br_s['eta_s']['ci95'][1]:.4f}] | "
            f"rat={br_s['ratio']['mean']:.2f}+-{br_s['ratio']['std']:.2f} CI=[{br_s['ratio']['ci95'][0]:.2f},{br_s['ratio']['ci95'][1]:.2f}] | "
            f"lmin={br_s['lam_min']['mean']:.3f}+-{br_s['lam_min']['std']:.3f} [{time.time()-t0:.1f}s]",
            flush=True,
        )

    # 8c. Hidden-IC ablation: macroscopic-only RS reconstruction of mw0 from chi(0) alone vs exact mw0!
    # Build exact RS lookup table for R_k(xi) = int_0^1 (1 + xi u^2)^{-(k+1)/2} du -> r_k^RS(chi)
    y_xi = np.linspace(np.log(0.003), np.log(2e3), 801)
    xis = np.exp(y_xi) - 1.0
    u_q = np.linspace(0.0, 1.0, 4001)
    Rk = {}
    for k in (2, 3, 4, 5):
        Rk[k] = np.array([float(np.trapezoid((1.0 + xi * u_q**2)**(-0.5 * (k + 1)), u_q)) for xi in xis])
    rs3 = rs_table(3)  # sorted by chi = g2/10
    # Match xi grid to chi_RS(xi)
    P2_q = 1.5 * u_q**2 - 0.5
    chi_xi = np.array([float(0.5 * np.trapezoid(P2_q * (1.0 + xi * u_q**2)**(-2.0), u_q) / Rk[3][i])
                       for i, xi in enumerate(xis)])
    ord_xi = np.argsort(chi_xi)
    chi_grid = chi_xi[ord_xi]
    rk_grids = {k: np.log(Rk[k][ord_xi] / (Rk[3][ord_xi]**(0.25 * (k + 1)))) for k in (2, 3, 4, 5)}
    rstabs = {k: rs_table(k) for k in (2, 3, 4, 5)}

    def macro_rs_mw0(chi0_vec):
        """Reconstruct ALL 4x4 multi-weight initial moments purely from macroscopic chi(0) alone!"""
        B = len(chi0_vec)
        out = np.zeros((B, 4, 4), dtype=np.float64)
        for j_w, k in enumerate((2, 3, 4, 5)):
            out[:, j_w, 0] = np.interp(chi0_vec, chi_grid, rk_grids[k])
            # Match g_2^(k) via xi -> wait: interpolate g_2^(k) directly via xi!
            # Even simpler: compute exact g_l^(k) along the same chi_grid!
            xi_val = np.interp(chi0_vec, chi_grid, xis[ord_xi])
            # For each trajectory compute exact RS moments g_2,4,6^(k) at xi_val
            for bi, xv in enumerate(xi_val):
                F_u = (1.0 + xv * u_q**2)**(-0.5 * (k + 1))
                F0 = np.trapezoid(F_u, u_q)
                for jl, ell in enumerate((2, 4, 6)):
                    Pl = np.polynomial.legendre.legval(u_q, np.eye(ell + 1)[ell])
                    out[bi, j_w, 1 + jl] = (2 * ell + 1) * np.trapezoid(Pl * F_u, u_q) / (F0 * 10.0)
        return out

    # Also test on non-RS / chemically imbalanced trajectories if cached or build 12 quickly!
    # Check if results/dataset_llqcd_nonrs.npz exists
    ic_ablation = {}
    test_sets = {"RS_Bjorken": ds["test_bjorken"], "RS_Gubser": ds["test_gubser"], "RS_random": ds["test_synthetic"]}
    if os.path.exists("results/dataset_llqcd_nonrs.npz"):
        ds_nr = load_all("results/dataset_llqcd_nonrs.npz")
        for sp_nr in ds_nr:
            test_sets[f"nonRS_{sp_nr}"] = ds_nr[sp_nr]

    for mtag in ("KLTC-MWGPK-w2345-a3", "KLTC-MWGPCK-w2345-a3", "KLTC-MWGPMK-w2345-a3"):
        jsons = sorted(glob.glob(f"results/runs_llqcd/{mtag}_n15_s*.json"))
        meta0 = json.load(open(jsons[0]))
        m = build(meta0["model"], meta0["n"])
        ic_res = {}
        for tname, d_t in test_sets.items():
            mw0_mac = macro_rs_mw0(np.asarray(d_t["chi"][:, 0], dtype=np.float64))
            b_exact = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in d_t.items()}
            b_macro = {**b_exact, "mw0": jnp.asarray(mw0_mac, dtype=jnp.float64)}
            e_ex, e_mc = [], []
            for jf in jsons:
                p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), pickle.load(open(jf[:-5] + ".pkl", "rb")))
                e_ex.append(float(np.sqrt(np.mean((np.asarray(simulate(m, p, b_exact, ETA_S_LL)[0]) - np.asarray(b_exact["chi"]))**2))))
                e_mc.append(float(np.sqrt(np.mean((np.asarray(simulate(m, p, b_macro, ETA_S_LL)[0]) - np.asarray(b_macro["chi"]))**2))))
            ic_res[tname] = dict(exact_mw0=[float(np.mean(e_ex)), float(np.std(e_ex))],
                                 macro_rs_mw0=[float(np.mean(e_mc)), float(np.std(e_mc))])
        ic_ablation[mtag] = ic_res
        print(f"  [Hidden-IC {mtag:22s}] " + " | ".join(
            f"{tn}: ex={v['exact_mw0'][0]*1e3:.2f} mac={v['macro_rs_mw0'][0]*1e3:.2f}" for tn, v in ic_res.items()), flush=True)

    return dict(scaling_audit=scaling_audit, bootstrap_8x80=boot_res, hidden_ic_ablation=ic_ablation)


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    jax.config.update("jax_enable_x64", True)
    t_all = time.time()
    m2 = run_major2_conservation()
    m8 = run_major8_stats_and_hidden_ic()
    out = dict(major2_conservation=m2, major8_stats_and_ic=m8)
    with open("results/npb_audit_part5b.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nSaved results/npb_audit_part5b.json ({time.time()-t_all:.1f}s)", flush=True)
