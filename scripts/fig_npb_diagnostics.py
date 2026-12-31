"""NPB Revision Diagnostic Figures (enlarged typography, separate symbols G_gram vs mathcal{R}(t) per Minor #12):
  1. npb_diagnostics.pdf (Fig. 10): 3-panel (pure-P4 symmetry, shear relaxation spectrum, trajectory-Jacobian SVD)
  2. linear_response.pdf (Fig. 9): 2-panel (normalised shear kernel mathcal{R}(t)/mathcal{R}(0) + complete-Jacobian tau_pi T/(eta/s))
  3. npb_conservation_ir.pdf (Fig. 8): 3-panel (IR-cutoff q_min scaling + pure-elastic comoving gluon number N(t)/N(0))
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import save

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

plt.rcParams.update({
    "axes.labelsize": 11.5,
    "axes.titlesize": 11.5,
    "xtick.labelsize": 10.2,
    "ytick.labelsize": 10.2,
    "legend.fontsize": 8.8,
})

p1 = json.load(open("results/npb_audit_part1.json"))
p2 = json.load(open("results/npb_audit_part2.json"))
p3ab = json.load(open("results/npb_audit_part3ab.json"))
p4a = json.load(open("results/npb_audit_part4a.json"))
p5a = json.load(open("results/npb_audit_part5a.json"))
p5b = json.load(open("results/npb_audit_part5b.json"))
ex = np.load("results/linear_response_40x16.npz")
lr = json.load(open("results/linear_response.json"))["40x16"]
tauR = 5.0 * 0.198

NPB_FIGS = r"C:\Users\maazk\.gemini\antigravity\brain\b932b63c-090b-451e-91b1-4bca0e6d15c3\scratch\npb_submission\figs"
REPO_ASSETS = r"C:\Users\maazk\Documents\LatentStructureRecovery\kinetic-liquid-networks\docs\assets"
SAVE_DIRS = ("results/figures", "paper/figs", NPB_FIGS)

# ==============================================================================
# FIGURE 10: 3-panel NPB Diagnostics (ALL legends cleanly OUTSIDE BELOW axes)
# ==============================================================================
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(10.6, 4.55), gridspec_kw=dict(wspace=0.40))

# --- Panel (a): Pure-P4 rotational-symmetry test ---
p4 = p1["p4_test"]
t_p4 = np.array(p4["t"]) / tauR
g40_ex = abs(p4["exact_llqcd"]["G4_0"])
ax1.plot(t_p4, np.array(p4["exact_llqcd"]["G2_from_4"]) / g40_ex, "k-", lw=2.2, label="ref. LL-QCD solver")

p4_styles = [
    ("KLTC-MWGPK-w2345-a3_n15", "constant Gram model (0)", "#1b9aaa", "--"),
    ("KLTC-MWGPCK-w2345-a3_n15", "chem.-modulated Gram (0)", "#2e8b57", ":"),
    ("KLTC-C-sym-fixcW_n5", "sym. single-weight, $n=5$ (5.1%)", "#0b3c6e", "-"),
    ("KLTC-C-sym-fixcW_n3", "sym. single-weight, $n=3$ (6.4%)", "#457b9d", "-."),
    ("KLTC-MW-w2345-a3_n15", "unconstrained MW (8.8%)", "#d08c3c", "-"),
]
for k, lab, col, ls in p4_styles:
    if k not in p4["models"]:
        continue
    g24 = np.array(p4["models"][k]["G2_from_4_s0"])
    g44_0 = abs(p4["models"][k]["G4_from_4_s0"][0])
    ax1.plot(t_p4, g24 / g44_0, color=col, ls=ls, lw=1.7, label=lab)
ax1.axhline(0, color="0.5", lw=0.7)
ax1.set_xlim(0, 12)
ax1.set_ylim(-0.095, 0.025)
ax1.set_xlabel(r"$t/\tau_R$")
ax1.set_ylabel(r"$\mathcal{R}_{2\leftarrow 4}(t)\,/\,|\mathcal{R}_4(0)|$")
ax1.set_title(r"(a) pure-$P_4$ harmonic decoupling", fontsize=11.0, loc="left")
ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, fontsize=8.4, handlelength=1.8, frameon=False, labelspacing=0.35)

# --- Panel (b): Cumulative spectral weight W(tilde_lambda) of R(t)/R(0) ---
ex_lams = np.array(p1["exact_l2_spectrum"]["evals_dimless"])
ex_ws = np.array(p1["exact_l2_spectrum"]["weights_norm"])
ex_cdf = np.cumsum(ex_ws)
ax2.step(np.r_[0.2, ex_lams], np.r_[0.0, ex_cdf], where="post", color="k", lw=2.2, label="ref. LL-QCD (40 modes)")
ax2.step([0.2, 1.0, 100.0], [0.0, 1.0, 1.0], where="post", color="0.55", ls=":", lw=1.7, label=r"RTA / closures ($\tilde\lambda=1$)")

def plot_mode_cdf(modes, lab, col, ls, mk):
    ms = sorted([md for md in modes if md["weight"] > 1e-4], key=lambda x: x["lam"])
    lams = np.array([md["lam"] for md in ms])
    ws = np.array([md["weight"] for md in ms])
    ws = ws / np.sum(ws)
    cdf = np.cumsum(ws)
    ax2.step(np.r_[0.2, lams, 100.0], np.r_[0.0, cdf, 1.0], where="post", color=col, ls=ls, lw=1.6, label=lab)
    ax2.scatter(lams, cdf, color=col, marker=mk, s=26, zorder=5)

plot_mode_cdf(p3ab["major7b_galerkin_info"]["modes"], "Galerkin projection (0 params)", "#c0392b", "--", "s")
plot_mode_cdf(p1["spectral_details"]["KLTC-MWGPK-w2345-a3_n15"]["modes"], "constant Gram model (Bj.)", "#1b9aaa", "-", "o")
plot_mode_cdf(p1["spectral_details"]["KLTC-MWGPCK-w2345-a3_n15"]["modes"], "chem.-modulated Gram", "#2e8b57", "-.", "^")
plot_mode_cdf(p1["spectral_details"]["KLTC-C-sym-fixcW_n5"]["modes"], "sym. single-weight, $n=5$", "#0b3c6e", "-", "d")

ax2.set_xscale("log")
ax2.set_xlim(0.25, 80)
ax2.set_ylim(-0.04, 1.06)
ax2.set_xlabel(r"dimensionless decay rate $\tilde\lambda_a$")
ax2.set_ylabel(r"cumulative weight $W(\tilde\lambda)$")
ax2.set_title(r"(b) shear relaxation spectrum", fontsize=11.0, loc="left")
ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, fontsize=8.4, handlelength=1.8, frameon=False, labelspacing=0.35)

# --- Panel (c): Trajectory-Jacobian SVD singular-value spectrum ---
svd = p2["major4_svd_identifiability"]
svd_curves = [
    ("llqcd|KLTC-C-sym-fixcW_n5|bjorken|chi_lneps", "sym. single-weight ($P=15$), Bj.", "#0b3c6e", "-", "o"),
    ("llqcd|KLTC-C-sym-fixcW_n5|bjorken+random|chi_lneps", "sym. single-weight ($P=15$), +rnd", "#0b3c6e", "--", "s"),
    ("llqcd|KLTC-MWGPK:w2345:a3_n15|bjorken|chi_lneps", "constant Gram ($P=36$), Bj. (6 zeros)", "#1b9aaa", "-", "^"),
    ("llqcd|KLTC-MWGPK:w2345:a3_n15|bjorken|chi_lneps_mw", "constant Gram ($P=36$), +mw obs.", "#1b9aaa", ":", "v"),
    ("llqcd|KLTC-MWGPCK:w2345:a3_n15|bjorken|chi_lneps", "chem.-mod. Gram ($P=45$), Bj.", "#2e8b57", "-", "d"),
    ("llqcd|KLTC-MWGPCK:w2345:a3_n15|bjorken+random|chi_lneps", "chem.-mod. Gram ($P=45$), +rnd", "#2e8b57", "--", "D"),
]
for key, lab, col, ls, mk in svd_curves:
    if key not in svd:
        continue
    sv = np.maximum(np.array(svd[key]["svals_rel"]), 1e-13)
    idx = np.arange(1, len(sv) + 1)
    ax3.plot(idx, sv, color=col, ls=ls, lw=1.6, marker=mk, ms=3.4, markevery=3, label=lab)
ax3.axhline(1e-2, color="0.5", ls=":", lw=0.8)
ax3.axhline(1e-10, color="#c0392b", ls=":", lw=0.8)
ax3.text(35.0, 2.5e-2, r"$10^{-2}$", fontsize=8.8, color="0.35")
ax3.text(2.5, 4.0e-10, r"nullspace ($\tilde L_0$)", fontsize=8.6, color="#c0392b")
ax3.set_yscale("log")
ax3.set_xlim(0.5, 46)
ax3.set_ylim(3e-14, 2.5)
ax3.set_xlabel(r"singular value index $k$")
ax3.set_ylabel(r"normalised singular value $s_k / s_1$")
ax3.set_title(r"(c) trajectory-Jacobian SVD", fontsize=11.0, loc="left")
ax3.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, fontsize=8.4, handlelength=1.8, frameon=False, labelspacing=0.35)

fig.subplots_adjust(left=0.075, right=0.988, top=0.92, bottom=0.41, wspace=0.42)
save(fig, "npb_diagnostics", dirs=SAVE_DIRS)
print("Saved overlap-free npb_diagnostics.pdf/png")

# ==============================================================================
# FIGURE 8: Updated linear_response.pdf (enlarged labels, legends & ticks)
# ==============================================================================
jac = p1["jacobian_summary"]
spec = p1["spectral_details"]
gal_info = p3ab["major7b_galerkin_info"]

fig2, (a1, a2) = plt.subplots(1, 2, figsize=(7.8, 3.95), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=1.08))
te = ex["t"]
a1.plot(te / tauR, -ex["G2"] / 0.4, "k-", lw=2.2)
a1.plot(te / tauR, np.exp(-te / tauR), color="#2e8b57", ls=":", lw=1.8)
G_gal = np.array(gal_info["G_gal"])
t_g = 0.04 * np.arange(len(G_gal))
a1.plot(t_g / tauR, -G_gal / 0.4, color="#c0392b", ls="--", lw=1.65)

for k, c, ls in [
    ("KLTC-C-lin_n5", "#7b2cbf", "--"),
    ("KLTC-MW-w2345-a3_n15", "#d08c3c", "-."),
    ("KLTC-C-sym-fixcW_n5", "#0b3c6e", "-"),
    ("KLTC-MWGPK-w2345-a3_n15", "#1b9aaa", "-"),
]:
    if k not in spec:
        continue
    G = np.array(spec[k]["G_jac"])
    t = 0.04 * np.arange(len(G))
    a1.plot(t / tauR, G / G[0], color=c, ls=ls, lw=1.55)
a1.set_yscale("symlog", linthresh=1e-5, linscale=0.5)
a1.set_xlim(0, 30)
a1.set_ylim(-3e-2, 1.2)
a1.set_yticks([-1e-2, -1e-4, 0, 1e-4, 1e-2, 1])
a1.axhline(0, color="0.6", lw=0.7)
a1.set_xlabel(r"$t/\tau_R$")
a1.set_ylabel(r"$\mathcal{R}(t)/\mathcal{R}(0)$")
a1.set_title("(a) shear response kernel", fontsize=11.0, loc="left")

rows = [
    ("KLTC-C-lin_n3", "learned $K$, $n=3$"),
    ("KLTC-C-lin_n5", "learned $K$, $n=5$"),
    ("KLTC-C_n5", "nonlinear coll. net, $n=5$"),
    ("KLTC-MW-w345-a3_n11", "unconstrained MW ($k=3$\u2013$5$)"),
    ("KLTC-MW-w2345-a3_n15", "unconstrained MW ($k=2$\u2013$5$)"),
    ("KLTC-MWRKP-w345-a3_n11", "Euclidean-PSD MW ($k=3$\u2013$5$)"),
    ("KLTC-MWGPK-w2345-a3_n15", "constant Gram model"),
    ("KLTC-MWGPCK-w2345-a3_n15", "chem.-modulated Gram"),
    ("KLTC-C-sym_n5", r"sym. $K=LL^{\!\top}$, $n=5$ (lrn. kin.)"),
    ("KLTC-C-sym-fixcW_n5", r"sym. single-weight, $n=5$"),
]
sets = [
    ("bjorken", "Bjorken", "o", "#0b3c6e"),
    ("bjorken+static", "+ static", "s", "#c0392b"),
    ("bjorken+random", "+ random", "^", "#2e8b57"),
    ("bjorken+random+static", "+ random + static", "D", "#d08c3c"),
]
for j, (lab_s, nm, mk, c) in enumerate(sets):
    for i, (m, _) in enumerate(rows):
        k = f"{lab_s}|{m}"
        if k in p4a:
            if p4a[k]["ratio_inf"] is None:
                a2.errorbar(13.5, i + (j - 1.5) * 0.14, fmt=mk, color=c, ms=5.0, mfc="white")
                continue
            v, e = p4a[k]["ratio_inf"]
        elif k in jac:
            v, e = jac[k]["ratio"]
        else:
            continue
        vv = np.clip(v, 2.5, 13.5)
        a2.errorbar(vv, i + (j - 1.5) * 0.14, xerr=e if (2.5 < v < 13.5 and e < 2) else None,
                    fmt=mk, color=c, ms=5.0, mfc=c if 2.5 < v < 13.5 else "white")
a2.axvline(6.326, color="k", lw=2.0)
a2.axvline(5.0, color="#2e8b57", ls=":", lw=1.8)
a2.set_yticks(range(len(rows)))
a2.set_yticklabels([r for _, r in rows], fontsize=9.2)
a2.set_xlim(2.5, 13.5)
a2.set_xlabel(r"$\tau_\pi T/(\eta/s)$  (open: off scale / neg. / div.)")
a2.set_title(r"(b) $\tau_\pi T/(\eta/s)$, complete Jacobian", fontsize=10.8, loc="left")

hl = [
    Line2D([], [], color="k", lw=2.2),
    Line2D([], [], color="#c0392b", ls="--", lw=1.65),
    Line2D([], [], color="#2e8b57", ls=":", lw=1.8),
    Line2D([], [], color="#7b2cbf", ls="--", lw=1.55),
    Line2D([], [], color="#d08c3c", ls="-.", lw=1.55),
    Line2D([], [], color="#0b3c6e", lw=1.55),
    Line2D([], [], color="#1b9aaa", lw=1.55),
]
ll = [
    "ref. LL-QCD (6.33)",
    f"Galerkin proj. ({gal_info['ratio']:.2f})",
    "RTA / closures (5.00)",
    r"learned $K$, unconstr.",
    "unconstrained MW",
    "sym. single-weight, $n=5$",
    "constant Gram model",
]
hm = [Line2D([], [], marker=mk, color=c, ls="none", ms=5.2) for _, _, mk, c in sets]
lm = ["Bjorken", "+ static", "+ random", "+ random + static"]
fig2.legend(hl, ll, loc="lower center", ncol=2, bbox_to_anchor=(0.31, 0.0), columnspacing=1.0, handlelength=1.9, fontsize=8.7)
fig2.legend(hm, lm, loc="lower center", ncol=2, bbox_to_anchor=(0.82, 0.02), columnspacing=1.0, title="training data", title_fontsize=9.2, fontsize=8.7)
fig2.subplots_adjust(left=0.09, right=0.985, top=0.91, bottom=0.42, wspace=1.12)
save(fig2, "linear_response", dirs=SAVE_DIRS)
print("Saved enlarged linear_response.pdf/png")

# ==============================================================================
# FIGURE 10: 2-panel IR-Cutoff Scaling (Major #1) & Comoving Number Conservation (Major #2)
# ==============================================================================
fig3, (bx1, bx2, bx3) = plt.subplots(1, 3, figsize=(10.6, 4.25), gridspec_kw=dict(width_ratios=[1.12, 1.0, 0.94], wspace=0.40))

# --- Panel (a): IR cutoff q_min scaling of Galerkin eigenvalues ---
ir = p5a["ir_cutoff_sweep"]
qmins = np.array([0.20, 0.10, 0.05, 0.02])
keys_q = [f"qmin_{q:.2f}" for q in qmins]

l2_k2345 = np.array([ir[k]["bases"]["k2345"]["lmax_l2"] for k in keys_q])
l6_k2345 = np.array([ir[k]["bases"]["k2345"]["lmax_l6"] for k in keys_q])
l2_k345  = np.array([ir[k]["bases"]["k345"]["lmax_l2"] for k in keys_q])
l6_k345  = np.array([ir[k]["bases"]["k345"]["lmax_l6"] for k in keys_q])
l2_k3456 = np.array([ir[k]["bases"]["k3456"]["lmax_l2"] for k in keys_q])

bx1.loglog(qmins, l6_k2345, "o-", color="#c0392b", lw=1.8, ms=5.5, label=r"$k=\{2,3,4,5\}$, $\ell=6$ ($\propto q_{\min}^{-1}$)")
bx1.loglog(qmins, l2_k2345, "s--", color="#d08c3c", lw=1.8, ms=5.2, label=r"$k=\{2,3,4,5\}$, $\ell=2$ ($\propto q_{\min}^{-1}$)")
bx1.loglog(qmins, l6_k345, "^-", color="#0b3c6e", lw=1.8, ms=5.5, label=r"IR-reg. $k=\{3,4,5\}$, $\ell=6$")
bx1.loglog(qmins, l2_k3456, "d-.", color="#2e8b57", lw=1.7, ms=5.2, label=r"IR-reg. $k=\{3,4,5,6\}$, $\ell=2$")
bx1.loglog(qmins, l2_k345, "v:", color="#1b9aaa", lw=1.8, ms=5.2, label=r"IR-reg. $k=\{3,4,5\}$, $\ell=2$")

# Reference 1/q_min guide slope
q_ref = np.array([0.025, 0.16])
bx1.loglog(q_ref, 38.0 / q_ref, color="0.45", ls=":", lw=1.1)
bx1.text(0.058, 1250, r"$\propto q_{\min}^{-1}$", fontsize=9.4, color="0.35")

from matplotlib.ticker import NullFormatter
bx1.invert_xaxis()
bx1.set_xticks([0.20, 0.10, 0.05, 0.02])
bx1.set_xticklabels(["0.20", "0.10", "0.05", "0.02"])
bx1.xaxis.set_minor_formatter(NullFormatter())
bx1.set_ylim(4.0, 2.5e4)
bx1.set_yticks([1e1, 1e2, 1e3, 1e4])
bx1.set_xlabel(r"infrared cutoff $q_{\min}$")
bx1.set_ylabel(r"max Galerkin eigenvalue $\tilde\lambda_{\max}$")
bx1.set_title(r"(a) IR quadratic-form domain", fontsize=11.0, loc="left")
bx1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.23), ncol=1, fontsize=8.4, handlelength=1.9, frameon=False, labelspacing=0.32)

# --- Panel (b): Comoving gluon number on pure elastic Gubser flow ---
m2 = p5b["major2_conservation"]["models"]
tr_free = m2["MWGPCK"]["traces_s0"]
tr_cons = m2["MWGPCK-cons"]["traces_s0"]

rho_g = np.array(tr_free["gubser_s"])
N_free_g = np.array(tr_free["gubser_N_ratio"])
N_cons_g = np.array(tr_cons["gubser_N_ratio"])

bx2.axhline(1.0, color="k", lw=2.0, label=r"ref. pure elastic ($\mathcal{N}/\mathcal{N}_0\equiv 1$)")
for i in range(min(6, N_free_g.shape[0])):
    bx2.plot(rho_g, N_free_g[i], color="#d08c3c", lw=1.35, alpha=0.82,
             label=(r"unconstrained $K_0$ (med. 3.3% Gubser drift)" if i == 0 else None))
bx2.plot(rho_g, N_cons_g[0], color="#1b9aaa", ls="--", lw=2.0, label=r"number-conserving ($\mathbf{e}_{k=2}^\top K_0=0$, 0.00%)")
bx2.set_xlim(-2.0, 2.0)
bx2.set_ylim(0.942, 1.012)
bx2.set_xlabel(r"Gubser de Sitter time $\rho$")
bx2.set_ylabel(r"comoving number $\mathcal{N}(\rho)/\mathcal{N}(-2)$")
bx2.set_title(r"(b) pure elastic Gubser ($\mathcal{C}_{\rm chem}\equiv 0$)", fontsize=10.8, loc="left")

# --- Panel (c): Static chemically perturbed initial states (no inset overlap!) ---
t_st = np.array(tr_free["static_t"])
N_free_st = np.array(tr_free["static_N_ratio"])
N_cons_st = np.array(tr_cons["static_N_ratio"])

bx3.axhline(1.0, color="k", lw=2.0)
for i in range(N_free_st.shape[0]):
    bx3.plot(t_st, N_free_st[i], color="#d08c3c", lw=1.35, alpha=0.82)
bx3.plot(t_st, N_cons_st[0], color="#1b9aaa", ls="--", lw=2.0)
bx3.set_xlim(0, 6)
bx3.set_ylim(0.968, 1.032)
bx3.set_xlabel(r"static time $t$")
bx3.set_ylabel(r"number ratio $\mathcal{N}(t)/\mathcal{N}(0)$")
bx3.set_title(r"(c) static chem. perturbation", fontsize=10.8, loc="left")

h_bc, l_bc = bx2.get_legend_handles_labels()
fig3.legend(h_bc, l_bc, loc="lower center", bbox_to_anchor=(0.69, 0.06), ncol=1, fontsize=8.6, handlelength=2.1, frameon=False, labelspacing=0.45)

fig3.subplots_adjust(left=0.075, right=0.988, top=0.91, bottom=0.40, wspace=0.42)
save(fig3, "npb_conservation_ir", dirs=SAVE_DIRS)
print("Saved overlap-free 3-panel npb_conservation_ir.pdf/png")
