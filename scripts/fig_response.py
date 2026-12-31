"""Figure: static shear response kernel of leading-log QCD (exact) vs networks, and the extracted
exact Eq. (12) shear-impulse tau_pi T/(eta/s) for every architecture and training set."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import save
from matplotlib.lines import Line2D

ex = np.load("results/linear_response_40x16.npz")
lr = json.load(open("results/linear_response.json"))["40x16"]
R = json.load(open("results/network_response.json"))
C, S = R["curves"], R["summary"]
tauR = 5 * 0.198   # lnnqgp.data_llqcd.ETA_S_LL
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.15), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.92))
te = ex["t"]
a1.plot(te / tauR, -ex["G2"] / 0.4, "k-", lw=2.0)
a1.plot(te / tauR, np.exp(-te / tauR), color="#2e8b57", ls=":", lw=1.6)
for k, lab, c, ls in [("bjorken|KLTC-C-lin_n5", "learned $K$, unconstrained", "#7b2cbf", "--"),
                      ("bjorken|KLTC-MW-w2345-a3_n15", "multi-weight, unconstrained", "#d08c3c", "-."),
                      ("bjorken|KLTC-C-sym-fixcW_n5", r"sym. PSD $K=LL^{\!\top}$, exact kin.", "#0b3c6e", "-"),
                      ("bjorken|KLTC-MWGPK-w2345-a3_n15", "MW Gram-PSD, exact kin.", "#1b9aaa", "-")]:
    G = np.array(C[k][0]["G2"]); t = 0.04 * np.arange(len(G))
    a1.plot(t / tauR, -G / 0.4, color=c, ls=ls, lw=1.45)
a1.set_yscale("symlog", linthresh=1e-5, linscale=0.5); a1.set_xlim(0, 30); a1.set_ylim(-3e-2, 1.2)
a1.set_yticks([-1e-2, -1e-4, 0, 1e-4, 1e-2, 1])
a1.axhline(0, color="0.6", lw=0.6)
a1.set_xlabel(r"$t/\tau_R$"); a1.set_ylabel(r"$G(t)/G(0)$")
a1.set_title("(a) shear response kernel", fontsize=9, loc="left")

rows = [("KLTC-C-lin_n3", "learned $K$, $n=3$"),
        ("KLTC-C-lin_n5", "learned $K$, $n=5$"),
        ("KLTC-MW-w345-a3_n11", "MW ($k=3$-$5$, unconstr.)"),
        ("KLTC-MW-w2345-a3_n15", "MW ($k=2$-$5$, unconstr.)"),
        ("KLTC-MWRKP-w345-a3_n11", "MW Eucl. PSD, exact kin."),
        ("KLTC-MWGPK-w2345-a3_n15", "MW Gram-PSD, exact kin."),
        ("KLTC-MWGPCK-w2345-a3_n15", "MW Gram-PSD + chem."),
        ("KLTC-C-sym_n5", r"$K=LL^{\!\top}$, $n=5$ (lrn. kin.)"),
        ("KLTC-C-sym-fixcW_n5", r"$K=LL^{\!\top}$, $n=5$ (exact kin.)")]
sets = [("bjorken", "Bjorken", "o", "#0b3c6e"), ("bjorken+static", "+ static", "s", "#c0392b"),
        ("bjorken+random", "+ random", "^", "#2e8b57"), ("bjorken+random+static", "+ random + static", "D", "#d08c3c")]
for j, (lab_s, nm, mk, c) in enumerate(sets):
    for i, (m, _) in enumerate(rows):
        k = f"{lab_s}|{m}"
        if k not in S:
            continue
        pair = S[k]["ratio_src"] if S[k].get("ratio_src") is not None else S[k]["ratio"]
        v, e = pair
        vv = np.clip(v, 2.5, 13.5)
        a2.errorbar(vv, i + (j - 1.5) * 0.14, xerr=e if (abs(v) < 13 and e < 2) else None, fmt=mk, color=c, ms=4.5,
                    mfc=c if 2.5 < v < 13.5 else "white")
a2.axvline(lr["tau_pi_T_over_eta_s"], color="k", lw=1.8)
a2.axvline(5.0, color="#2e8b57", ls=":", lw=1.6)
a2.set_yticks(range(len(rows))); a2.set_yticklabels([r for _, r in rows], fontsize=7.6)
a2.set_xlim(2.5, 13.5); a2.set_xlabel(r"$\tau_\pi T/(\eta/s)$   (open: off scale or negative)")
a2.set_title(r"(b) $\tau_\pi T/(\eta/s)$ from exact shear impulse", fontsize=9, loc="left")
hl = [Line2D([], [], color="k", lw=2.0), Line2D([], [], color="#2e8b57", ls=":", lw=1.6),
      Line2D([], [], color="#7b2cbf", ls="--", lw=1.45), Line2D([], [], color="#d08c3c", ls="-.", lw=1.45),
      Line2D([], [], color="#0b3c6e", lw=1.45), Line2D([], [], color="#1b9aaa", lw=1.45)]
ll = [f"exact LL-QCD ({lr['tau_pi_T_over_eta_s']:.2f})", "RTA / physics closures (5)",
      r"learned $K$, unconstrained", "multi-weight, unconstrained",
      r"sym. PSD $K=LL^{\!\top}$, exact kin.", "MW Gram-PSD, exact kin."]
hm = [Line2D([], [], marker=mk, color=c, ls="none", ms=4.5) for _, _, mk, c in sets]
lm = ["Bjorken", "+ static", "+ random", "+ random + static"]
fig.legend(hl, ll, loc="lower center", ncol=2, bbox_to_anchor=(0.31, 0.0), columnspacing=1.2, handlelength=2.0, fontsize=7.5)
fig.legend(hm, lm, loc="lower center", ncol=2, bbox_to_anchor=(0.82, 0.01), columnspacing=1.2, title="training data", title_fontsize=7.8, fontsize=7.5)
fig.subplots_adjust(left=0.075, right=0.985, top=0.92, bottom=0.38, wspace=0.92); save(fig, "linear_response")
print("saved")
