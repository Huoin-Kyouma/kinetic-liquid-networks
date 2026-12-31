"""Physics read-out of the trained kinetic liquid networks.

1. One-neuron linear KLTC: compare learned (c, W, kappa) with DNMR (-2/5, -5/7, 1).
2. KLTC n=3: learned time constants kappa_i * tau_R.
3. Attractor plots (Bjorken P_L/P vs w = tau/tau_R; Gubser P_s/P vs rho).
4. Error vs initial Knudsen number (where does the advantage come from?).
"""
import glob
import json
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, FixedFormatter  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from figstyle import save  # noqa: E402
from lnnqgp.data import ETA_S, load_all  # noqa: E402

RUNS, FIG = "results/runs", "results/figures"
COL = {"exact": "k", "aHydro": "#2e8b57", "DNMR": "#c0392b", "KLTC": "#1f6fb2", "GRU": "#d08c3c", "NODE-K": "#e38d8d", "LTC": "#8e6bbf"}


def lp(tag):
    return pickle.load(open(f"{RUNS}/{tag}.pkl", "rb"))


def pred(tag):
    return dict(np.load(f"{RUNS}/{tag}_pred.npz"))


def main():
    out = {}
    # ---- 1. one-neuron linear KLTC vs DNMR
    rows = []
    for f in sorted(glob.glob(f"{RUNS}/KLTC-lin_n1_s*.pkl")):
        p = pickle.load(open(f, "rb"))
        rows.append(dict(c=float(p["c"][0]), W=float(p["W"][0, 0]), kappa=float(np.exp(p["log_kappa"][0]))))
    out["kltc_lin_n1"] = rows
    out["dnmr"] = dict(c=-0.4, W=-5 / 7, kappa=1.0)
    # ---- 2. learned time constants
    kap = {}
    for f in sorted(glob.glob(f"{RUNS}/KLTC_n*_s*.pkl")):
        p = pickle.load(open(f, "rb"))
        kap[os.path.basename(f)[:-4]] = np.exp(p["log_kappa"]).round(3).tolist()
    out["kappa"] = kap
    # learned leak factors of the physics-initialised KLTC, per microscopic theory
    exact = {"results/runs": "rta: kappa_l = 1", "results/runs_diff": "diff: kappa_l = 6/(l(l+1)) = 1, 0.30, 0.14",
             "results/runs_etaT": "rta + eta/s(T): kappa_l = 1"}
    phys = {}
    for d, lab in exact.items():
        for nn in (2, 3):
            ks = [np.exp(pickle.load(open(f, "rb"))["log_kappa"]) for f in sorted(glob.glob(f"{d}/KLTC-phys_n{nn}_s*.pkl"))]
            if ks:
                ks = np.array(ks)
                phys[f"{lab} | n={nn}"] = dict(mean=ks.mean(0).round(3).tolist(), std=ks.std(0).round(3).tolist(), seeds=len(ks))
    out["kltc_phys_kappa"] = phys
    json.dump(out, open("results/interpretation.json", "w"), indent=1)
    print(json.dumps(out, indent=1))

    data = load_all("results/dataset.npz")
    tags = {"aHydro": "aHydro_n1_s0", "DNMR": "DNMR_n1_s0", "KLTC": "KLTC-phys_n2_s0", "GRU": "GRU_n32_s0", "NODE-K": "NODE-K_n8_s0", "LTC": "LTC_n8_s0"}
    P = {k: pred(v) for k, v in tags.items() if os.path.exists(f"{RUNS}/{v}_pred.npz")}

    # ---- 3. attractor plots
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.9), sharey="row", sharex="row")
    names = {"KLTC": "kinetic liquid network (2 neurons)", "aHydro": "anisotropic hydrodynamics", "GRU": "GRU"}
    for row, (s, xl) in enumerate([("test_bjorken", r"$w=\tau/\tau_R$"), ("test_gubser", r"$\rho$")]):
        d = data[s]
        idx = np.argsort(d["xi0"])[:: max(1, len(d["xi0"]) // 24)]
        if s == "test_bjorken":
            tauR = 5 * ETA_S / np.exp(d["lneps"] / 4)
            X = np.exp(d["s"])[None, :] / tauR
        else:
            X = np.broadcast_to(d["s"], d["chi"].shape)
        for col, name in enumerate(["aHydro", "KLTC", "GRU"]):
            ax = axes[row, col]
            for i in idx:
                ax.plot(X[i], 1 + 4 * d["chi"][i], color="k", lw=2.0, alpha=0.3, solid_capstyle="round")
                if name in P:
                    ax.plot(X[i], 1 + 4 * P[name][s + "/chi"][i], color=COL[name], lw=0.9)
            if s == "test_bjorken":
                ax.set_xscale("log")
            ax.set_ylim(-0.2, 2.8)
            ax.set_xlabel(xl)
            if row == 0:
                ax.set_title(names[name], fontsize=9)
        axes[row, 0].set_ylabel(("Gubser (unseen)\n" + r"$P_s/P$") if row else ("Bjorken (training)\n" + r"$P_L/P$"))
    hs = [Line2D([], [], color="k", lw=2.0, alpha=0.3, label="exact kinetic theory")] + \
         [Line2D([], [], color=COL[k], lw=1.2, label=names[k]) for k in ("aHydro", "KLTC", "GRU")]
    fig.legend(handles=hs, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "attractor")

    # ---- 4. error vs initial Knudsen number
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    lab = {"KLTC": "kinetic liquid network (2 neurons)", "aHydro": "aHydro", "NODE-K": "neural ODE"}
    for ax, s in zip(axes, ["test_bjorken", "test_gubser"]):
        d = data[s]
        for name in ["DNMR", "aHydro", "LTC", "NODE-K", "GRU", "KLTC"]:
            if name not in P:
                continue
            e = np.sqrt(np.mean((P[name][s + "/chi"] - d["chi"]) ** 2, 1))
            ax.scatter(d["w0"], e, s=7, color=COL[name], label=lab.get(name, name), alpha=0.85, linewidths=0)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"initial inverse Knudsen number $w_0=\tau_0/\tau_R$" if s == "test_bjorken" else r"$\hat T_0/(5\eta/s)$")
        ax.set_title("Bjorken (training geometry)" if s == "test_bjorken" else "Gubser (unseen)", fontsize=9)
        if s == "test_gubser":
            ax.xaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 3]))
            ax.xaxis.set_major_formatter(FixedFormatter(["0.3", "0.5", "1", "2", "3"]))
            ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel(r"per-trajectory RMSE of $\chi$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, markerscale=2.2, bbox_to_anchor=(0.5, -0.03), columnspacing=1.4, handletextpad=0.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "error_vs_knudsen")


if __name__ == "__main__":
    main()
