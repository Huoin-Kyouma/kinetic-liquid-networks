"""NPB Final Targeted Polish (Part 7):
  1. Outlier audit for Major #1 / Sec. 5.1:
     - Inspect all 64 paired N_u=24 trajectories (PosChem & Pure Elastic, Gubser & random)
       to count how many trajectories have |eps_neg|/eps > 1%;
     - Re-solve the worst outlier trajectories at N_u = 32 and N_u = 40 to test angular convergence;
     - Re-evaluate all Table S24B models on the clean subset (|eps_neg|/eps <= 1%) to confirm
       whether any ranking changes.
  2. Generate new main-text 2-panel Figure (fig_paired_iso.pdf / .png):
     - Panel (a): Initial radial energy spectra p^3 f_bar(p) vs p/T for two strictly positive
       distributions sharing IDENTICAL eps(0) = 1, chi(0) = -0.075 (and identical angular harmonics
       g_l(0)), differing only in radial shape (soft exp(-q) vs hard q^2 exp(-q));
     - Panel (b): Subsequent pure-elastic Bjorken shear evolution chi(ln tau) for reference
       discrete solver (State A vs State B, diverging sharply), blind single-weight / macro-RS
       model (single overlapping trajectory), and multi-weight MWGPCK-cons resolving both branches.
"""
import json
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import pickle
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from lnnqgp.data import _grid
from lnnqgp.data_llqcd import ETA_S_LL, XI_COLL, make_solver
from lnnqgp.flows import Flow, bjorken, gubser
from lnnqgp.llqcd import LLQCD
from lnnqgp.multiweight import moments_from_f
from npb_audit_part4b_poschem_elastic import LLQCD_PosChem
from figstyle import save

os.chdir(os.path.join(os.path.dirname(__file__), ".."))
DS = 0.04
NPB_FIGS = r"C:\Users\maazk\.gemini\antigravity\brain\b932b63c-090b-451e-91b1-4bca0e6d15c3\scratch\npb_submission\figs"
REPO_ASSETS = r"C:\Users\maazk\Documents\LatentStructureRecovery\kinetic-liquid-networks\docs\assets"
SAVE_DIRS = ("results/figures", "paper/figs", NPB_FIGS)


def solve_single_nu(mode, sp, T0, xi0, a_arr, ath_arr, asg_arr, nt, nu):
    if mode == "poschem":
        Lq = LLQCD_PosChem(nq=40, nu=nu, qmin=0.2, qmax=30.0, xi=XI_COLL, chem=1.0, eta_ref=ETA_S_LL)
    else:
        Lq = LLQCD(nq=40, nu=nu, qmin=0.2, qmax=30.0, xi=XI_COLL, chem=0.0, eta_ref=ETA_S_LL)
    if sp == "test_gubser":
        flow = gubser(-2.0, 2.0)
        s_ev, _ = _grid(flow.s0, flow.s1)
    else:
        s_ev = DS * np.arange(nt)
        s_half = 0.5 * DS * np.arange(len(a_arr))
        cs_a = CubicSpline(s_half, a_arr)
        cs_ath = CubicSpline(s_half, ath_arr)
        cs_asg = CubicSpline(s_half, asg_arr)
        flow = Flow(
            name=f"synth_nu{nu}", s0=float(s_ev[0]), s1=float(s_ev[-1]),
            a=lambda s: cs_a(s), theta=lambda s: cs_ath(s) / cs_a(s), sigma=lambda s: cs_asg(s) / cs_a(s),
        )
    f0, lnS0 = Lq.initial(float(T0), float(xi0))
    y0 = np.concatenate([[lnS0], f0.ravel()])
    ivp = solve_ivp(Lq.rhs, (flow.s0, flow.s1), y0, t_eval=s_ev, method="BDF", args=(flow,),
                    rtol=1e-6, atol=1e-9)
    w_q = Lq.norm * Lq.V[:, None] * Lq.wu[None, :]
    chi = np.empty(nt)
    max_neg_e = 0.0
    min_f = float("inf")
    chi_min, chi_max = float("inf"), -float("inf")
    n_ds_neg, n_ds_chk = 0, 0
    for k in range(nt):
        S = np.exp(ivp.y[0, k])
        fk = ivp.y[1:, k].reshape(Lq.nq, Lq.nu)
        eps, Ps, _, _ = Lq.moments(fk, S)
        chi[k] = 0.75 * (Ps / eps - 1.0 / 3.0)
        chi_min = min(chi_min, float(chi[k]))
        chi_max = max(chi_max, float(chi[k]))
        min_f = min(min_f, float(np.min(fk)))
        e_pos = float(np.sum(w_q * Lq.q[:, None] * np.maximum(fk, 0.0)))
        e_neg = float(np.sum(w_q * Lq.q[:, None] * np.abs(np.minimum(fk, 0.0))))
        max_neg_e = max(max_neg_e, e_neg / max(e_pos, 1e-30))
        if k % 5 == 0:
            c_el, _, _ = Lq.collision(fk)
            c_ch = Lq.chemistry(fk)
            c_tot = c_el + (c_ch if isinstance(c_ch, np.ndarray) else 0.0)
            mask = fk > 1e-12
            psi = np.where(mask, np.log((1.0 + np.maximum(fk, 1e-300)) / np.maximum(fk, 1e-300)), 0.0)
            n_ds_chk += 1
            if float(np.sum(w_q * psi * c_tot)) < -1e-9:
                n_ds_neg += 1
    return dict(chi=chi, max_neg_e=max_neg_e, min_f=min_f,
                chi_range=[chi_min, chi_max], ds_neg_frac=float(n_ds_neg / max(n_ds_chk, 1)))


def run_outlier_audit():
    print("=== PART 7A: Negative-Tail Outlier Audit & Clean-Subset Ranking Check ===", flush=True)
    t0 = time.time()
    z24 = np.load("results/dataset_llqcd_poschem_elastic_nu24_paired.npz", allow_pickle=False)

    # 1. Re-compute per-trajectory max_neg_e at N_u=24 for all 64 trajectories (quick check on stored initial params)
    # Wait: even faster — solve_single_nu at nu=24 for the 16 synthetic trajectories of poschem & elastic (takes ~25s)
    # and identify every trajectory with max_neg_e > 0.01, then refine the worst ones to N_u=32 and N_u=40!
    per_traj = {}
    outlier_refine = {}
    for mode in ("poschem", "elastic"):
        z16 = np.load(f"results/dataset_llqcd_{mode}.npz", allow_pickle=False)
        for sp in ("test_gubser", "test_synthetic"):
            neg_es = []
            chi_ranges = []
            nt = z24[f"{mode}/{sp}/chi"].shape[1]
            for i in range(16):
                r24 = solve_single_nu(
                    mode, sp, z24[f"{mode}/{sp}/T0"][i], z24[f"{mode}/{sp}/xi0"][i],
                    z24[f"{mode}/{sp}/a"][i], z24[f"{mode}/{sp}/ath"][i], z24[f"{mode}/{sp}/asg"][i],
                    nt, nu=24,
                )
                neg_es.append(r24["max_neg_e"])
                chi_ranges.append(r24["chi_range"])
            neg_arr = np.array(neg_es)
            n_gt1 = int(np.sum(neg_arr > 0.01))
            n_gt5 = int(np.sum(neg_arr > 0.05))
            idx_gt1 = [int(k) for k in np.where(neg_arr > 0.01)[0]]
            worst_i = int(np.argmax(neg_arr))
            per_traj[f"{mode}/{sp}"] = dict(
                neg_e_all=neg_arr.tolist(),
                n_gt_1pct=n_gt1,
                n_gt_5pct=n_gt5,
                idx_gt_1pct=idx_gt1,
                worst_idx=worst_i,
                worst_neg_e_nu24=float(neg_arr[worst_i]),
                worst_chi_range=chi_ranges[worst_i],
                worst_T0=float(z24[f"{mode}/{sp}/T0"][worst_i]),
                worst_xi0=float(z24[f"{mode}/{sp}/xi0"][worst_i]),
            )
            print(
                f"  [{mode:7s}/{sp:14s}] >1%: {n_gt1}/16 (idx={idx_gt1}), >5%: {n_gt5}/16 | "
                f"worst idx={worst_i}: neg_E={neg_arr[worst_i]*100:.2f}%, chi in [{chi_ranges[worst_i][0]:.3f},{chi_ranges[worst_i][1]:.3f}] "
                f"[{time.time()-t0:.1f}s]",
                flush=True,
            )

            # Refine the worst outlier trajectory on test_synthetic (and worst Gubser) at N_u=32 and N_u=40
            if neg_arr[worst_i] > 0.01:
                ref_rec = {}
                chis_ref = {}
                for nu_r in (16, 24, 32, 40):
                    rr = solve_single_nu(
                        mode, sp, z24[f"{mode}/{sp}/T0"][worst_i], z24[f"{mode}/{sp}/xi0"][worst_i],
                        z24[f"{mode}/{sp}/a"][worst_i], z24[f"{mode}/{sp}/ath"][worst_i], z24[f"{mode}/{sp}/asg"][worst_i],
                        nt, nu=nu_r,
                    )
                    chis_ref[nu_r] = rr["chi"]
                    ref_rec[f"nu{nu_r}"] = dict(
                        max_neg_e=rr["max_neg_e"], min_f=rr["min_f"], ds_neg_frac=rr["ds_neg_frac"],
                    )
                for nu_r in (16, 24, 32):
                    ref_rec[f"nu{nu_r}"]["rmse_vs_nu40"] = float(np.sqrt(np.mean((chis_ref[nu_r] - chis_ref[40])**2)))
                outlier_refine[f"{mode}/{sp}/idx{worst_i}"] = ref_rec
                print(
                    f"    -> Refine worst ({mode}/{sp} idx={worst_i}) N_u=16->24->32->40: "
                    f"neg_E={ref_rec['nu16']['max_neg_e']*100:.2f}% -> {ref_rec['nu24']['max_neg_e']*100:.2f}% -> "
                    f"{ref_rec['nu32']['max_neg_e']*100:.2f}% -> {ref_rec['nu40']['max_neg_e']*100:.2f}% | "
                    f"ds_neg(24/32/40)=({ref_rec['nu24']['ds_neg_frac']*100:.1f}/{ref_rec['nu32']['ds_neg_frac']*100:.1f}/{ref_rec['nu40']['ds_neg_frac']*100:.1f})% | "
                    f"RMSE vs nu40 (16/24/32)=({ref_rec['nu16']['rmse_vs_nu40']*1e3:.3f}/{ref_rec['nu24']['rmse_vs_nu40']*1e3:.3f}/{ref_rec['nu32']['rmse_vs_nu40']*1e3:.3f})e-3",
                    flush=True,
                )

    # 2. Check clean-subset (|eps_neg|/eps <= 1%) model rankings vs full 16-traj N_u=24 rankings
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from lnnqgp.models import build, simulate
    from npb_audit_part3ab import build_ll_hydro
    from npb_audit_part5a_ir_galerkin_and_nonlinear import galerkin_blocks_for_weights, eval_mw_ode_numpy
    from npb_audit_part5b_conservation_and_stats import build_mwgpck_conserved
    from npb_audit_part5c_timestep_and_tails import simulate_substep

    p3ab = json.load(open("results/npb_audit_part3ab.json"))
    tc = p3ab["major7a_transport_coeffs"]["g40_c1"]
    gal2345_c1, _, _ = galerkin_blocks_for_weights(make_solver(40, 16, 30.0, chem=1.0), (2, 3, 4, 5), use_continuum_gram=True)
    gal2345_c0, _, _ = galerkin_blocks_for_weights(make_solver(40, 16, 30.0, chem=0.0), (2, 3, 4, 5), use_continuum_gram=True)
    pos_ckpts = pickle.load(open("results/part6_poschem_params.pkl", "rb"))
    el_ckpts = pickle.load(open("results/part6_elastic_params.pkl", "rb"))

    clean_eval = {}
    for mode, g2345, ckpts in [("poschem", gal2345_c1, pos_ckpts), ("elastic", gal2345_c0, el_ckpts)]:
        clean_eval[mode] = {}
        for sp in ("test_gubser", "test_synthetic"):
            neg_arr = np.array(per_traj[f"{mode}/{sp}"]["neg_e_all"])
            keep = np.where(neg_arr <= 0.01)[0]
            pref = f"{mode}/{sp}/"
            d_clean = {k[len(pref):]: z24[k][keep] for k in z24.files if k.startswith(pref)}
            sp_out = {"n_clean": int(len(keep)), "n_total": 16, "models": {}}

            # Baselines
            m_rsh = build("KLTC-phys", 3)
            p_rsh = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), m_rsh.init(jax.random.PRNGKey(0)))
            m_lldnmr = build_ll_hydro("LL-DNMR", tc["eta_s"], tc["R_pi"], tc["tau_pipi_over_taupi"])
            b_j = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in d_clean.items()}
            for lab, mod, par in [("RSH (n=3)", m_rsh, p_rsh), ("LL-DNMR", m_lldnmr, {})]:
                cp = np.asarray(simulate(mod, par, b_j, ETA_S_LL)[0], dtype=jnp.float64)
                sp_out["models"][lab] = float(np.sqrt(np.mean((cp - d_clean["chi"])**2)))
            for lab, occ in [("MW-Galerkin (BDF)", False), ("MW-Gal-Occ (BDF)", True)]:
                ev = eval_mw_ode_numpy((2, 3, 4, 5), g2345, {sp: d_clean}, method="BDF", occ_scale=occ, splits=(sp,))
                sp_out["models"][lab] = float(ev[sp]["rmse_chi"])

            # Learned models
            specs = [
                ("Sym. PSD exact kin. (n=5)", build("KLTC-C-sym-fixcW", 5), 1),
                ("MWGPK", build("KLTC-MWGPK:w2345:a3", 15), 1),
                ("MWGPCK", build("KLTC-MWGPCK:w2345:a3", 15), 1),
                ("MWGPMK", build("KLTC-MWGPMK:w2345:a3", 15), 1),
            ]
            if mode == "elastic":
                specs.append(("MWGPCK-cons", build_mwgpck_conserved((2, 3, 4, 5), 3, chem_gate="scalar"), 1))
                specs.append(("MWGPMK-K2Lock (k=3-5)", build("KLTC-MWGPMK:w345:a3", 11), 4))
            for lab, mod, sub in specs:
                rmses = []
                for pd in ckpts[lab]:
                    fp = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in pd.items()}
                    cp = np.asarray(simulate_substep(mod, fp, b_j, ETA_S_LL, substeps=sub)[0], dtype=jnp.float64)
                    rmses.append(float(np.sqrt(np.mean((cp - d_clean["chi"])**2))))
                sp_out["models"][lab] = float(np.mean(rmses))

            clean_eval[mode][sp] = sp_out
            print(f"  [Clean subset {mode}/{sp}: {len(keep)}/16 trajectories, |eps_neg|/eps <= 1%]", flush=True)
            for lab, val in sp_out["models"].items():
                print(f"    {lab:26s}: {val*1e3:5.2f}e-3", flush=True)

    return dict(per_traj_nu24=per_traj, outlier_nu_refinement=outlier_refine, clean_subset_rankings=clean_eval)


def build_paired_iso_figure():
    """Generate clean 2-panel main-text Figure showing paired iso-(eps, chi) states:
      Panel (a): Distinct initial radial energy spectra p^3 f_bar(p) sharing identical eps(0)=1, chi(0)=-0.075, g_l(0);
      Panel (b): Diverging pure-elastic Bjorken shear stress chi(ln tau) for ref. solver vs blind single-weight vs MWGPCK-cons."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from lnnqgp.models import build, simulate
    from npb_audit_part5b_conservation_and_stats import build_mwgpck_conserved

    print("\n=== PART 7B: Generating Paired Iso-(eps, chi) Main-Text Figure ===", flush=True)
    Lq = make_solver(40, 16, 30.0, chem=0.0)
    fl = bjorken(1.0, np.e**4)
    s_ev, half_ev = _grid(fl.s0, fl.s1)
    a_ev, ath_ev, asg_ev = fl.rates_s(half_ev)

    # Strictly under-occupied fugacity RS pair (no condensate regime, r_2 < 0 for both states):
    # State A: unit-fugacity RS-Bose (xi0=5, A=1.0, r_2 = -0.10); State B: under-occupied hard RS-Bose (xi0=5, A=0.35, r_2 = -0.36)
    # Identical eps(0) = 1, identical chi(0) = -0.173, identical ALL energy-weighted angular moments g_l(0)!
    xi0 = 5.0
    r_ang = np.sqrt(1.0 + xi0 * Lq.u**2)
    fA = 1.0 / np.expm1(Lq.q[:, None] * r_ang[None, :])
    epsA, _, _, _ = Lq.moments(fA, 1.0)
    lnSA = 0.25 * np.log(1.0 / epsA)
    SA = np.exp(lnSA)

    fB = 0.35 / np.expm1(Lq.q[:, None] * r_ang[None, :])
    epsB, _, _, _ = Lq.moments(fB, 1.0)
    lnSB = 0.25 * np.log(1.0 / epsB)
    SB = np.exp(lnSB)

    _, _, _, FuA = Lq.moments(fA, SA)
    _, _, _, FuB = Lq.moments(fB, SB)
    g0A = Lq.legendre_g(FuA)[1:7] / 10.0
    g0B = Lq.legendre_g(FuB)[1:7] / 10.0

    solA = Lq.solve(fl, 1.0, 0.0, s_ev, dense_jac=True, mw=True, f0=fA, lnS0=lnSA)
    solB = Lq.solve(fl, 1.0, 0.0, s_ev, dense_jac=True, mw=True, f0=fB, lnS0=lnSB)

    # Evaluate trained pure-elastic models (seed 0 from cached part6_elastic_params.pkl)
    el_ckpts = pickle.load(open("results/part6_elastic_params.pkl", "rb"))
    m_cons = build_mwgpck_conserved((2, 3, 4, 5), 3, chem_gate="scalar")
    p_cons = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in el_ckpts["MWGPCK-cons"][0].items()}
    m_sw = build("KLTC-C-sym-fixcW", 5)
    p_sw = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in el_ckpts["Sym. PSD exact kin. (n=5)"][0].items()}

    def eval_pair(sol, g0_vec):
        b = dict(
            chi=jnp.asarray(sol["chi"][None, :], dtype=jnp.float64),
            lneps=jnp.asarray(sol["lneps"][None, :], dtype=jnp.float64),
            a=jnp.asarray(a_ev[None, :], dtype=jnp.float64),
            ath=jnp.asarray(ath_ev[None, :], dtype=jnp.float64),
            asg=jnp.asarray(asg_ev[None, :], dtype=jnp.float64),
            g0=jnp.asarray(g0_vec[None, :], dtype=jnp.float64),
            mw0=jnp.asarray(sol["mw"][0:1], dtype=jnp.float64),
        )
        cp_mw = np.asarray(simulate(m_cons, p_cons, b, ETA_S_LL)[0][0], dtype=jnp.float64)
        cp_sw = np.asarray(simulate(m_sw, p_sw, b, ETA_S_LL)[0][0], dtype=jnp.float64)
        return cp_mw, cp_sw

    mwA, swA = eval_pair(solA, g0A)
    mwB, swB = eval_pair(solB, g0B)
    assert np.max(np.abs(swA - swB)) < 1e-12  # Single-weight is strictly blind!

    # Physical momentum p = q * S, with T(0) = eps(0)^{1/4} = 1; plot p^3 f_bar(p) / (2 pi^2 E_NORM) so area = 1!
    E_NORM = np.pi**2 / 30.0
    pA = Lq.q * SA
    pB = Lq.q * SB
    fbarA = 0.5 * (fA @ Lq.wu)
    fbarB = 0.5 * (fB @ Lq.wu)
    # Also compute Bose-Einstein equilibrium reference at T = 1 for visual scale
    p_ref = np.linspace(0.05, 14.0, 400)
    spec_be = (p_ref**3 / np.expm1(p_ref)) / (2.0 * np.pi**2 * E_NORM)
    specA = (pA**3 * fbarA) / (2.0 * np.pi**2 * E_NORM)
    specB = (pB**3 * fbarB) / (2.0 * np.pi**2 * E_NORM)

    plt.rcParams.update({
        "axes.labelsize": 11.2,
        "axes.titlesize": 11.2,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 8.6,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.15), gridspec_kw=dict(width_ratios=[1.0, 1.12], wspace=0.32))

    # Panel (a): Initial radial energy density distribution p^3 f_bar(p)
    r2A = float(solA["mw"][0, 0, 0])
    r2B = float(solB["mw"][0, 0, 0])
    ax1.plot(pA, specA, color="#0b3c6e", lw=2.2, label=rf"State A: RS-Bose ($r_2={r2A:+.2f}$, softer)")
    ax1.fill_between(pA, 0, specA, color="#0b3c6e", alpha=0.10)
    ax1.plot(pB, specB, color="#c0392b", lw=2.2, ls="--", label=rf"State B: under-occupied ($r_2={r2B:+.2f}$, harder)")
    ax1.fill_between(pB, 0, specB, color="#c0392b", alpha=0.10)
    ax1.plot(p_ref, spec_be, color="0.55", lw=1.4, ls=":", label="Bose\u2013Einstein eq. ($r_2=0$)")
    ax1.set_xlim(0.0, 14.0)
    ax1.set_ylim(0.0, 0.28)
    ax1.set_xlabel(r"momentum $p / T(0)$")
    ax1.set_ylabel(r"radial energy weight $p^3 \bar f(p)\,/\,(2\pi^2\varepsilon_{\rm norm})$")
    ax1.set_title(r"(a) identical $(\varepsilon,\chi,g_\ell)$ at $t_0$, distinct radial spectra", fontsize=10.5, loc="left")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, frameon=False, handlelength=2.0, labelspacing=0.35)

    # Panel (b): Diverging shear stress evolution chi(ln tau)
    ax2.plot(s_ev, solA["chi"], color="k", lw=2.2, label="ref. pure elastic: State A (softer)")
    ax2.plot(s_ev, solB["chi"], color="k", lw=2.2, ls="--", label="ref. pure elastic: State B (harder)")
    ax2.plot(s_ev, mwA, color="#1b9aaa", lw=1.8, ls="-", label="number-conserving Gram model: State A")
    ax2.plot(s_ev, mwB, color="#1b9aaa", lw=1.8, ls="--", label="number-conserving Gram model: State B")
    ax2.plot(s_ev, swA, color="#d08c3c", lw=2.0, ls=":", label="single-weight / macro-RS IC (identical A & B)")
    ax2.axhline(0.0, color="0.65", lw=0.7)
    ax2.set_xlim(0.0, 4.0)
    ax2.set_ylim(-0.24, 0.01)
    ax2.set_xlabel(r"Bjorken logarithmic time $\ln(\tau/\tau_0)$")
    ax2.set_ylabel(r"normalised shear stress $\chi$")
    ax2.set_title(r"(b) subsequent pure-elastic shear evolution", fontsize=10.5, loc="left")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, frameon=False, handlelength=2.2, labelspacing=0.30)

    fig.subplots_adjust(left=0.085, right=0.985, top=0.91, bottom=0.40, wspace=0.32)
    save(fig, "paired_iso", dirs=SAVE_DIRS)
    # Also save PNG to repo assets
    import shutil
    shutil.copyfile("results/figures/paired_iso.png", os.path.join(REPO_ASSETS, "paired_iso.png"))
    print("Saved overlap-free paired_iso.pdf/png", flush=True)
    return dict(
        chi0=float(solA["chi"][0]),
        r2_A=float(solA["mw"][0, 0, 0]),
        r2_B=float(solB["mw"][0, 0, 0]),
        true_split_rmse=float(np.sqrt(np.mean((solA["chi"] - solB["chi"])**2))),
        true_split_max=float(np.max(np.abs(solA["chi"] - solB["chi"]))),
        mw_rmse=float(np.sqrt(0.5 * (np.mean((mwA - solA["chi"])**2) + np.mean((mwB - solB["chi"])**2)))),
        sw_rmse=float(np.sqrt(0.5 * (np.mean((swA - solA["chi"])**2) + np.mean((swB - solB["chi"])**2)))),
    )


if __name__ == "__main__":
    t_all = time.time()
    if "--fig-only" in sys.argv:
        build_paired_iso_figure()
        sys.exit(0)
    out_outliers = run_outlier_audit()
    out_fig = build_paired_iso_figure()
    out = dict(outlier_audit=out_outliers, paired_figure=out_fig)
    with open("results/npb_audit_part7.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nSaved results/npb_audit_part7.json ({time.time()-t_all:.1f}s)", flush=True)
