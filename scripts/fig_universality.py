"""Figures for the universality study: transfer error per microscopic theory, and learned leak factors."""
import glob, json, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from selection import val_selected
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from figstyle import save

THEORIES = [("results/runs", "RTA"), ("results/runs_diff", "small-angle"), ("results/runs_etaT", r"RTA, $\eta/s(T)$"),
            ("results/runs_nonrs", "RTA,\nnon-RS initial"), ("results/runs_coupled", "non-diagonal\nnonlinear kernel"),
            ("results/runs_llqcd", "leading-log\nQCD")]
# n = None: number of neurons chosen per setting by Bjorken validation (scripts/selection.py), never by test error
MODELS = [("DNMR", 1, "DNMR", "#c0392b"), ("aHydro", 1, "aHydro", "#2e8b57"), ("RSH", 5, "RS-closed hierarchy n=5 (untrained)", "#9bc98a"),
          (("GRU", "GRU-g0"), 32, "GRU", "#d08c3c"), ("KLTC-phys-lin", None, "minimal network (8 or 15 params)", "#0b3c6e"),
          ("KLTC-C-lin", None, "linear collision matrix (21 or 55 params)", "#7b2cbf")]


def get(d, m, n, key):
    if n is None:
        n = val_selected(d, m, ns=(2, 3) if m == "KLTC-phys-lin" else (3, 5))[0]
        if n is None:
            return (np.nan, 0)
    ms = m if isinstance(m, tuple) else (m,)
    v = [json.load(open(f))["results"][key]["rmse_chi"] for mm in ms for f in glob.glob(f"{d}/{mm}_n{n}_s*.json")]
    return (np.mean(v), np.std(v)) if v else (np.nan, 0)


fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.5), sharex=True)
for ax, key, title in zip(axes, ["test_gubser", "test_synthetic"], ["Gubser flow (unseen)", "random uniaxial flows (unseen)"]):
    w = 0.13
    for j, (m, n, lab, c) in enumerate(MODELS):
        mu = [get(d, m, n, key)[0] for d, _ in THEORIES]
        sd = [get(d, m, n, key)[1] for d, _ in THEORIES]
        ax.bar(np.arange(len(THEORIES)) + (j - 2.5) * w, mu, w, yerr=sd, color=c, label=lab, capsize=1.5,
               error_kw=dict(lw=0.7, capthick=0.7))
    ax.set_yscale("log"); ax.set_xticks(range(len(THEORIES))); ax.set_xticklabels([t for _, t in THEORIES])
    ax.set_ylabel(r"RMSE of $\chi$"); ax.set_title(title, fontsize=9, loc="left"); ax.grid(axis="x", alpha=0)
    ax.set_ylim(3e-6, 1.0)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=1.5)
fig.tight_layout(rect=(0, 0.075, 1, 1)); save(fig, "universality")

# learned leak factors, n=3
fig, ax = plt.subplots(figsize=(3.6, 2.9))
exact = {"results/runs": [1, 1], "results/runs_diff": [1, 6 / 20], "results/runs_etaT": [1, 1], "results/runs_nonrs": [1, 1]}
KT = THEORIES[:4]
for k, (d, lab) in enumerate(KT):
    ks = np.array([np.exp(pickle.load(open(f, "rb"))["log_kappa"]) for f in sorted(glob.glob(f"{d}/KLTC-phys-lin_n3_s*.pkl"))])
    ks = ks[:, :2]
    for i in range(2):
        ax.errorbar(k + (i - 0.5) * 0.25, ks[:, i].mean(), ks[:, i].std(), fmt="o", color=["#0b3c6e", "#d08c3c"][i], ms=4.5, capsize=2)
        ax.plot([k + (i - 0.5) * 0.25 - 0.1, k + (i - 0.5) * 0.25 + 0.1], [exact[d][i]] * 2, "k-", lw=1.8)
ax.set_xticks(range(4)); ax.set_xticklabels([t.replace("\n", "\n") for _, t in KT], fontsize=7)
ax.set_ylabel(r"learned $\kappa_\ell = \tau_\ell/\tau_R$"); ax.set_ylim(0, 1.2); ax.grid(axis="x", alpha=0)
hs = [Line2D([], [], marker="o", color="#0b3c6e", ls="none", ms=4.5, label=r"neuron 1 ($\ell=2$, shear)"),
      Line2D([], [], marker="o", color="#d08c3c", ls="none", ms=4.5, label=r"neuron 2 ($\ell=4$, non-hydro)"),
      Line2D([], [], color="k", lw=1.8, label="exact kinetic theory")]
fig.legend(handles=hs, loc="lower center", ncol=1, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.2, 1, 1)); save(fig, "learned_kappa")
print("ok")
