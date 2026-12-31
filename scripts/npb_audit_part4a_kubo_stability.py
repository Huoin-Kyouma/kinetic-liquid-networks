"""NPB Targeted Revision Audit Part 4a:
Audit Kubo integral convergence (eigenvalues Re(lambda_a) <= 0 with nonzero shear-response overlap)
across ALL trained seeds and ALL four training protocols in setting (f).
Distinguishes:
  1. Convergent infinite-time Kubo integrals: -e0^T K_eff^{-1} c_eff and -2 (e0^T K_eff^{-2} c_eff)/(e0^T K_eff^{-1} c_eff)^2
     (strictly valid iff every active eigenvalue with |w_a| > 1e-10 has Re(lambda_a) > 0).
  2. Finite-window [0, 60] trapezoidal integral of G(t) (explains why an unstable mode with lambda=-0.001
     and tiny overlap w ~ 1.8e-4 yielded a deceptive finite number over t in [0, 60]).
"""
import glob
import json
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import pickle
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import eig, expm

from lnnqgp.models import build
from lnnqgp.data_llqcd import ETA_S_LL


def analyze_complete_jacobian(model, params, eta=ETA_S_LL, T=1.0, t_max=60.0, ds=0.04, active_tol=1e-10):
    tauR = 5.0 * eta / T
    h0 = jnp.zeros((1, model.n), dtype=jnp.float64)
    z0 = jnp.zeros((1,), dtype=jnp.float64)
    t0 = jnp.array([tauR], dtype=jnp.float64)
    J_h = np.asarray(
        jax.jacfwd(lambda hv: model.dh(params, hv[None, :], z0, z0, t0)[0])(jnp.zeros(model.n, dtype=jnp.float64)),
        dtype=jnp.float64,
    )
    c = np.asarray(
        jax.jacfwd(lambda sv: model.dh(params, h0, jnp.array([sv], dtype=jnp.float64), z0, t0)[0])(0.0),
        dtype=jnp.float64,
    )
    K = -tauR * J_h
    e0 = np.zeros(model.n, dtype=np.float64); e0[0] = 1.0

    # Spectral decomposition of K (dimensionless eigenvalues lambda_a * tauR)
    evals, V = eig(K)
    Vinv_c = np.linalg.lstsq(V, c, rcond=None)[0]
    # G(t) = e0^T V diag(exp(-lam t/tauR)) V^{-1} c = sum_a (V[0,a] * Vinv_c[a]) exp(-lam_a t/tauR)
    # Normalised weights of G(t)/G(0): since G(0) = e0^T c = c[0], w_a = V[0,a] * Vinv_c[a] / c[0]
    raw_w = V[0, :] * Vinv_c
    norm_w = raw_w / c[0]

    active_mask = np.abs(norm_w) > active_tol
    active_lams = evals[active_mask]
    active_ws = norm_w[active_mask]

    unstable_mask = active_mask & (evals.real <= 0.0)
    n_unstable_all = int(np.sum(evals.real <= 0.0))
    n_unstable_active = int(np.sum(unstable_mask))
    convergent = (n_unstable_active == 0)

    min_re_all = float(np.min(evals.real))
    min_re_active = float(np.min(active_lams.real)) if len(active_lams) else float("nan")
    unstable_modes = [
        dict(lam_re=float(evals[i].real), lam_im=float(evals[i].imag),
             weight_re=float(norm_w[i].real), weight_im=float(norm_w[i].imag),
             weight_abs=float(abs(norm_w[i])))
        for i in np.where(unstable_mask)[0]
    ]

    # Exact infinite-time Kubo integrals (valid ONLY when convergent).
    # Uses exact active-mode spectral sum when K has decoupled zero modes (e.g. conserved number in K_0).
    if convergent:
        if np.linalg.cond(K) < 1e12:
            v1 = np.linalg.solve(K, c)
            v2 = np.linalg.solve(K, v1)
            I0_inf = float(tauR * (e0 @ v1))
            I1_inf = float((tauR**2) * (e0 @ v2))
        else:
            I0_inf = float((tauR * c[0] * np.sum(active_ws / active_lams)).real)
            I1_inf = float(((tauR**2) * c[0] * np.sum(active_ws / (active_lams**2))).real)
        eta_inf = float(-(T / 2.0) * I0_inf)
        tau_inf = float(I1_inf / I0_inf)
        ratio_inf = float(tau_inf * T / eta_inf)
    else:
        eta_inf = float("nan")
        tau_inf = float("nan")
        ratio_inf = float("nan")

    # Finite-window [0, t_max] trapezoidal integral (for direct diagnostic comparison)
    t = ds * np.arange(int(round(t_max / ds)) + 1)
    G_src = np.array([float(e0 @ expm(-K * ti / tauR) @ c) for ti in t])
    I0_fin = float(np.trapezoid(G_src, t))
    I1_fin = float(np.trapezoid(t * G_src, t))
    eta_fin = float(-(T / 2.0) * I0_fin)
    tau_fin = float(I1_fin / I0_fin)
    ratio_fin = float(tau_fin * T / eta_fin)
    G_min_rel = float(np.min(G_src / G_src[0]))

    # Formal algebraic inverse even when non-convergent (to diagnose what -K^{-1} c would yield)
    try:
        v1_alg = np.linalg.solve(K, c)
        v2_alg = np.linalg.solve(K, v1_alg)
        I0_alg = float(tauR * (e0 @ v1_alg))
        I1_alg = float((tauR**2) * (e0 @ v2_alg))
        eta_alg = float(-(T / 2.0) * I0_alg)
        ratio_alg = float((I1_alg / I0_alg) * T / eta_alg)
    except Exception:
        eta_alg, ratio_alg = float("nan"), float("nan")

    return dict(
        convergent=convergent,
        n_unstable_all=n_unstable_all,
        n_unstable_active=n_unstable_active,
        min_re_all=min_re_all,
        min_re_active=min_re_active,
        unstable_modes=unstable_modes,
        eta_inf=eta_inf, ratio_inf=ratio_inf,
        eta_fin60=eta_fin, ratio_fin60=ratio_fin,
        eta_alg=eta_alg, ratio_alg=ratio_alg,
        G_min_rel=G_min_rel,
    )


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    specs = [
        ("results/runs_llqcd", "bjorken"),
        ("results/runs_llqcd_static", "bjorken+static"),
        ("results/runs_llqcd_multigeom", "bjorken+random"),
        ("results/runs_llqcd_multigeom_static", "bjorken+random+static"),
    ]
    keep = {
        "KLTC-C-lin_n3", "KLTC-C-lin_n5", "KLTC-C_n5",
        "KLTC-C-sym_n3", "KLTC-C-sym_n5", "KLTC-C-sym-ns1_n5",
        "KLTC-C-sym-fixc_n5", "KLTC-C-sym-fixcW_n3", "KLTC-C-sym-fixcW_n5",
        "KLTC-MW-w345-a3_n11", "KLTC-MW-w2345-a3_n15",
        "KLTC-MWRKP-w345-a3_n11", "KLTC-MWRP-w2345-a3_n15",
        "KLTC-MWGPK-w2345-a3_n15", "KLTC-MWGPCK-w2345-a3_n15", "KLTC-MWGPMK-w2345-a3_n15",
    }
    all_res = {}
    any_unstable = []
    for d, lab in specs:
        for jf in sorted(glob.glob(f"{d}/*.json")):
            tag = os.path.basename(jf)[:-5]
            base, seed_s = tag.rsplit("_s", 1)
            if base not in keep:
                continue
            meta = json.load(open(jf))
            mname = re.sub(r"-ns[0-9.]+$", "", meta["model"])
            m = build("KLTC-phys" if mname == "RSH" else mname, meta["n"])
            pk = jf[:-5] + ".pkl"
            if not os.path.exists(pk):
                continue
            params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), pickle.load(open(pk, "rb")))
            info = analyze_complete_jacobian(m, params)
            key = f"{lab}|{base}"
            all_res.setdefault(key, []).append(dict(seed=int(seed_s), **info))
            if not info["convergent"] or info["min_re_active"] < 0.02:
                any_unstable.append((key, int(seed_s), info))

    print("=== Models with non-convergent or very slow (Re(lam) < 0.02) active shear modes ===")
    for key, sd, info in any_unstable:
        print(
            f"  {key:46s} s{sd}: conv={str(info['convergent']):5s} "
            f"min_re_act={info['min_re_active']:+.5f} "
            f"eta_inf={info['eta_inf']:.4f} rat_inf={info['ratio_inf']:.3f} | "
            f"fin60=({info['eta_fin60']:.4f}, {info['ratio_fin60']:.3f}) | "
            f"alg=({info['eta_alg']:.4f}, {info['ratio_alg']:.3f}) | "
            f"unstab={info['unstable_modes']}"
        )

    print("\n=== Per-model summary for key Table 3 / S10 models (infinite-time vs fin60) ===")
    summary = {}
    for key, lst in sorted(all_res.items()):
        n_conv = sum(1 for r in lst if r["convergent"])
        fin_eta = [r["eta_fin60"] for r in lst]
        fin_rat = [r["ratio_fin60"] for r in lst]
        inf_eta = [r["eta_inf"] for r in lst if r["convergent"]]
        inf_rat = [r["ratio_inf"] for r in lst if r["convergent"]]
        summary[key] = dict(
            seeds=len(lst),
            n_convergent=n_conv,
            min_re_active_per_seed=[r["min_re_active"] for r in lst],
            unstable_modes_per_seed=[r["unstable_modes"] for r in lst],
            eta_inf=([float(np.mean(inf_eta)), float(np.std(inf_eta))] if n_conv == len(lst) else None),
            ratio_inf=([float(np.mean(inf_rat)), float(np.std(inf_rat))] if n_conv == len(lst) else None),
            eta_fin60=[float(np.mean(fin_eta)), float(np.std(fin_eta))],
            ratio_fin60=[float(np.mean(fin_rat)), float(np.std(fin_rat))],
            per_seed=lst,
        )
        if n_conv < len(lst) or (inf_rat and abs(np.mean(inf_rat) - np.mean(fin_rat)) > 0.05):
            print(
                f"  DIFF/DIV {key:46s}: conv={n_conv}/{len(lst)} "
                f"inf={summary[key]['ratio_inf']} fin60={[round(x,3) for x in summary[key]['ratio_fin60']]} "
                f"min_re={[round(x,5) for x in summary[key]['min_re_active_per_seed']]}"
            )

    with open("results/npb_audit_part4a.json", "w") as f:
        json.dump(summary, f, indent=1)
    print("\nSaved results/npb_audit_part4a.json")
