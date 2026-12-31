"""Static linear response predicted by trained networks (they were trained on expanding flows only).

For each trained model: start from the l=2 (shear) or l=4 perturbation of an equilibrium plasma used in
scripts/linear_response.py, evolve with sigma = theta = 0, and extract the same quantities:
    eta/s = -(T/2) int G dt,  tau_pi = int t G dt / int G dt,  tau_4 = int t G_4 dt / int G_4 dt."""
import glob, json, os, pickle, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import jax, jax.numpy as jnp
import numpy as np
from numpy.polynomial import legendre as L
from lnnqgp.llqcd import LLQCD
from lnnqgp.multiweight import moments_from_f
from lnnqgp.models import build, simulate
from lnnqgp.data_llqcd import XI_COLL, ETA_S_LL, make_solver

EPS, DS, T1 = 1e-4, 0.04, 60.0
Lq = make_solver()
fbe = np.ones(Lq.nu)[None, :] / np.expm1(Lq.q)[:, None]
mw_be = moments_from_f(Lq, fbe, 1.0)


def initial(ell, eps=EPS):
    """Moments of the perturbed equilibrium, in the same (raw) convention as the training data; the
    network's equilibrium response (eps = 0) is subtracted afterwards, so grid offsets cancel exactly."""
    Pl = L.legval(Lq.u, np.eye(ell + 1)[ell])
    f = fbe - eps * Pl[None, :] * Lq.q[:, None] * fbe * (1 + fbe)
    mw = moments_from_f(Lq, f, 1.0)
    eps_, Ps, _, Fu = Lq.moments(f, 1.0)
    g = Lq.legendre_g(Fu)
    return mw, g[1:7] / 10, 0.75 * (Ps / eps_ - 1 / 3), np.log(eps_)


def batch(ell, eps=EPS):
    mw, g0, chi0, le0 = initial(ell, eps)
    n = int(round(T1 / DS))
    z = np.zeros((1, 2 * n + 1))
    return {"chi": jnp.asarray(np.full((1, n + 1), chi0)), "lneps": jnp.asarray(np.full((1, n + 1), le0)),
            "a": jnp.ones((1, 2 * n + 1)), "ath": jnp.asarray(z), "asg": jnp.asarray(z),
            "g0": jnp.asarray(g0[None]), "mw0": jnp.asarray(mw[None])}, np.exp(le0 / 4)


def stats(t, G):
    I0 = np.trapezoid(G, t); return I0, np.trapezoid(t * G, t) / I0


def run(model, params, eta):
    out = {}
    b2, T = batch(2)
    chi, le, h = simulate(model, params, b2, eta, return_h=True)
    chi_eq, _, h_eq = simulate(model, params, batch(2, 0.0)[0], eta, return_h=True)
    t = DS * np.arange(chi.shape[1])
    G2 = (np.asarray(chi[0]) - np.asarray(chi_eq[0])) / EPS
    I0, tau_pi = stats(t, G2)
    eta_s = -(T / 2) * I0
    out.update(eta_s=float(eta_s), tau_pi=float(tau_pi), ratio=float(tau_pi * T / eta_s), G2=G2.tolist(),
               G2_min_rel=float(np.min(G2 / G2[0])))        # < 0: the kernel changes sign (not completely monotone)
    # Exact equilibrium Jacobian shear-impulse response G_src(t) = e_0^T exp(-K_eff t / tau_R) c_eff,
    # where K_eff = -tau_R * d(dh/dt)/dh|_{h=0, sigma=0} = K + dN_c/dh|_0 includes any nonlinear
    # collision correction N_c(h) and c_eff = d(dh/dt)/dsigma|_{h=0, sigma=0} includes any residual drive.
    if model.dh is not None and params:
        from scipy.linalg import eig, expm
        tauR_eq = 5.0 * eta / float(T)
        h0 = jnp.zeros((1, model.n), dtype=jnp.float64)
        z0 = jnp.zeros((1,), dtype=jnp.float64)
        t0 = jnp.array([tauR_eq], dtype=jnp.float64)
        J_h = np.asarray(jax.jacfwd(lambda hv: model.dh(params, hv[None, :], z0, z0, t0)[0])(
            jnp.zeros(model.n, dtype=jnp.float64)), dtype=np.float64)
        c = np.asarray(jax.jacfwd(lambda sv: model.dh(params, h0, jnp.array([sv], dtype=jnp.float64), z0, t0)[0])(
            0.0), dtype=np.float64)
        K = -tauR_eq * J_h
        e0 = np.zeros(model.n); e0[0] = 1.0
        # Spectral stability check: infinite-time Kubo integrals converge iff every active mode
        # overlapping with G_src(t) (|w_a| > 1e-10) has strictly positive Re(lambda_a * tau_R).
        evals, V = eig(K)
        norm_w = (V[0, :] * np.linalg.lstsq(V, c, rcond=None)[0]) / c[0]
        active = np.abs(norm_w) > 1e-10
        unstable = active & (evals.real <= 0.0)
        kubo_convergent = bool(not np.any(unstable))
        lam_min_active = float(np.min(evals[active].real)) if np.any(active) else float("nan")
        if kubo_convergent:
            if np.linalg.cond(K) < 1e12:
                v1 = np.linalg.solve(K, c)
                v2 = np.linalg.solve(K, v1)
                I0_inf = float(tauR_eq * (e0 @ v1))
                I1_inf = float((tauR_eq**2) * (e0 @ v2))
            else:
                I0_inf = float((tauR_eq * c[0] * np.sum(norm_w[active] / evals[active])).real)
                I1_inf = float(((tauR_eq**2) * c[0] * np.sum(norm_w[active] / (evals[active]**2))).real)
            eta_inf = float(-(float(T) / 2.0) * I0_inf)
            tp_inf = float(I1_inf / I0_inf)
            rat_inf = float(tp_inf * float(T) / eta_inf)
        else:
            eta_inf = tp_inf = rat_inf = float("nan")
        G_src = np.array([e0 @ expm(-K * ti / tauR_eq) @ c for ti in t])
        I0s, tps = stats(t, G_src)
        ess = -(float(T) / 2.0) * I0s
        out.update(kubo_convergent=kubo_convergent, lam_min_active=lam_min_active,
                   eta_s_src=eta_inf, tau_pi_src=tp_inf, ratio_src=rat_inf,
                   eta_s_src_fin60=float(ess), tau_pi_src_fin60=float(tps), ratio_src_fin60=float(tps * float(T) / ess),
                   G2_src_min_rel=float(np.min(G_src / G_src[0])),
                   G2_src_dabs_max=float(np.max(np.diff(np.abs(G_src)))))
    if model.n >= 2:
        b4, _ = batch(4)
        _, _, h4 = simulate(model, params, b4, eta, return_h=True)
        G4 = (np.asarray(h4[0, :, 1]) - np.asarray(h_eq[0, :, 1])) / EPS
        out.update(tau4=float(stats(t, G4)[1]), G4=G4.tolist())
    return out


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    res = {}
    specs = [("results/runs_llqcd", "bjorken"), ("results/runs_llqcd_multigeom", "bjorken+random"),
             ("results/runs_llqcd_static", "bjorken+static"), ("results/runs_llqcd_multigeom_static", "bjorken+random+static"), ("results/runs_llqcd_rev", "gubser")]
    keep = ["KLTC-C-lin_n3", "KLTC-C-lin_n5", "KLTC-C_n3", "KLTC-C_n5", "KLTC-MW-w345-a3_n11", "KLTC-MW-w2345-a3_n15", "KLTC-MWRP-w2345-a3_n15", "KLTC-MWRP-w345-a3_n11",
            "KLTC-MWGPK-w2345-a3_n15", "KLTC-MWGPCK-w2345-a3_n15", "KLTC-MWGPMK-w2345-a3_n15", "KLTC-MWGPM-w2345-a3_n15",
            "KLTC-MWGPK-w345-a3_n11", "KLTC-MWGPCK-w345-a3_n11", "KLTC-MWGPMK-w345-a3_n11", "KLTC-MWGPM-w345-a3_n11",
            "MLC_n3", "KLTC-phys-lin_n3", "aHydro_n1", "DNMR_n1", "RSH_n3", "KLTC-phys-lin_n1", "KLTC-MWRKP-w345-a3_n11", "KLTC-C-sym_n3", "KLTC-C-sym_n5", "KLTC-C-sym-ns1_n3", "KLTC-C-sym-ns1_n5", "TOH_n1", "KLTC-C-sym-fixc_n3", "KLTC-C-sym-fixc_n5", "KLTC-C-sym-fixcW_n3", "KLTC-C-sym-fixcW_n5"]
    for d, lab in specs:
        for f in sorted(glob.glob(f"{d}/*.json")):
            tag = os.path.basename(f)[:-5]
            base = tag.rsplit("_s", 1)[0]
            if base not in keep:
                continue
            meta = json.load(open(f))
            import re
            name = re.sub(r"-ns[0-9.]+$", "", meta["model"])
            m = build("KLTC-phys" if name == "RSH" else name, meta["n"])
            pk = f[:-5] + ".pkl"
            params = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(pk, "rb"))) if os.path.exists(pk) else {}
            r = run(m, params, ETA_S_LL)
            res.setdefault(f"{lab}|{base}", []).append(r)
    summary = {}
    for k, rs in res.items():
        a = lambda key: np.array([r[key] for r in rs if key in r])
        summary[k] = dict(seeds=len(rs), eta_s=[a("eta_s").mean(), a("eta_s").std()],
                          G2_min_rel=float(a("G2_min_rel").min()),
                          ratio=[a("ratio").mean(), a("ratio").std()],
                          tau_pi=[a("tau_pi").mean(), a("tau_pi").std()],
                          eta_s_src=([a("eta_s_src").mean(), a("eta_s_src").std()] if len(a("eta_s_src")) else None),
                          ratio_src=([a("ratio_src").mean(), a("ratio_src").std()] if len(a("ratio_src")) else None),
                          G2_src_min_rel=(float(a("G2_src_min_rel").min()) if len(a("G2_src_min_rel")) else None),
                          tau4=([a("tau4").mean(), a("tau4").std()] if len(a("tau4")) else None),
                          tau4_over_tauR=([(a("tau4") / (5 * ETA_S_LL)).mean(), (a("tau4") / (5 * ETA_S_LL)).std()] if len(a("tau4")) else None))
        print(f"{k:55s} tau_pi T={summary[k]['tau_pi'][0]:.3f}+-{summary[k]['tau_pi'][1]:.3f} eta/s={summary[k]['eta_s'][0]:.4f}+-{summary[k]['eta_s'][1]:.4f}  tau_pi T/(eta/s)={summary[k]['ratio'][0]:.3f}+-{summary[k]['ratio'][1]:.3f}"
              + (f"  tau4/tauR={summary[k]['tau4_over_tauR'][0]:.3f}+-{summary[k]['tau4_over_tauR'][1]:.3f}" if summary[k]['tau4_over_tauR'] else ""))
    json.dump(dict(summary=summary, curves={k: [{kk: vv for kk, vv in r.items()} for r in rs] for k, rs in res.items()}),
              open("results/network_response.json", "w"))
