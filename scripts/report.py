"""Aggregate runs into a results table and figures."""
import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import save  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lnnqgp.data import load_all  # noqa: E402

RUNS = "results/runs"
FIG = "results/figures"
SETS = ["test_bjorken", "test_gubser", "test_synthetic"]
ORDER = ["NS", "MIS", "DNMR", "TOH", "aHydro", "RSH", "MLC", "GRU", "GRU-rate", "GRU-K", "NODE", "LTC", "NODE-K", "LTC-K", "NODE-affine", "KLTC-lin", "KLTC", "KLTC-phys-lin-fixcW", "KLTC-phys-lin", "KLTC-phys", "KLTC-phys-wr", "KLTC-C-lin-fixcW", "KLTC-C-lin", "KLTC-C-sym-fixcW", "KLTC-C-sym", "KLTC-C", "GRU-g0", "NODE-K-g0"]
COLORS = {"NS": "#9e9e9e", "MIS": "#7d7d7d", "DNMR": "#4d4d4d", "TOH": "#333333",
          "GRU": "#d08c3c", "GRU-rate": "#e0a458", "GRU-K": "#b8732a", "GRU-g0": "#d08c3c",
          "NODE": "#c75b5b", "NODE-K": "#e38d8d", "NODE-K-g0": "#e38d8d", "NODE-affine": "#a83838",
          "LTC": "#8e6bbf", "LTC-K": "#b49ad9",
          "aHydro": "#2e8b57", "RSH": "#6aa84f", "MLC": "#8c564b",
          "KLTC-lin": "#7fb3d5", "KLTC": "#1f6fb2",
          "KLTC-phys-lin-fixcW": "#2a9d8f", "KLTC-phys-lin": "#5b8fc7", "KLTC-phys": "#0b3c6e", "KLTC-phys-wr": "#123456",
          "KLTC-C-lin-fixcW": "#9b5de5", "KLTC-C-lin": "#b185db",
          "KLTC-C-sym-fixcW": "#1d3557", "KLTC-C-sym": "#457b9d", "KLTC-C": "#7b2cbf"}


def load_runs(rundir=RUNS):
    runs = defaultdict(list)
    for f in sorted(glob.glob(f"{rundir}/*.json")):
        d = json.load(open(f))
        if "-sym" in d["model"] and "llqcd" in rundir:
            continue                      # symmetric collision networks for LLQCD: reported in tables/llqcd_response.tex
        runs[(d["model"], d["n"])].append(d)
    return runs


def table(runs):
    rows = []
    for (m, n), rs in runs.items():
        row = dict(model=m, n=n, params=0 if m == "RSH" else rs[0]["params"], seeds=len(rs))
        for s in SETS:
            v = np.array([r["results"][s]["rmse_chi"] for r in rs], dtype=float)
            dv = np.array([r["results"][s]["frac_diverged"] for r in rs])
            le = np.array([r["results"][s]["rmse_lneps"] for r in rs], dtype=float)
            row[s] = (np.nanmean(v), np.nanstd(v), dv.mean(), np.nanmean(le))
        rows.append(row)
    key = lambda r: (ORDER.index(r["model"]) if r["model"] in ORDER else 99, r["n"] or 0)
    rows.sort(key=key)
    lines = ["| model | hidden | params | seeds | Bjorken (test) RMSE chi | Gubser (OOD) RMSE chi | random flows (OOD) RMSE chi |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        cells = []
        for s in SETS:
            mu, sd, dv, le = r[s]
            c = f"{mu:.4f} ± {sd:.4f}" if r["seeds"] > 1 else f"{mu:.4f}"
            if dv > 0:
                c += f" ({100*dv:.0f}% diverged)"
            cells.append(c)
        lines.append(f"| {r['model']} | {r['n'] if r['n'] is not None else '-'} | {r['params']} | {r['seeds']} | " + " | ".join(cells) + " |")
    return "\n".join(lines), rows


def latex_table(rows, label, caption):
    rows = [r for r in rows if r["model"] != "KLTC-MW:w3:a3"]     # drop internal MW-code sanity check duplicate
    names = {"NS": "Navier--Stokes", "MIS": "MIS", "DNMR": "DNMR", "TOH": "third-order hydro", "aHydro": "aHydro (RS closure)", "RSH": "RSH (untrained)", "MLC": "learned closure (ML moment closure)", "KLTC-phys-lin": "KLTC-phys, no MLP", "KLTC-phys-lin-fixcW": "KLTC-phys, exact kin.", "KLTC-phys-wr": "KLTC-phys, weak reg.", "KLTC-C": "KLTC + collision net", "KLTC-C-lin": "KLTC + linear collision matrix", "KLTC-C-lin-fixcW": "KLTC + linear $K$, exact kin.", "KLTC-C-sym": "KLTC + symmetric PSD $K$", "KLTC-C-sym-fixcW": "KLTC + sym.\\ PSD $K$, exact kin.",
             "KLTC-MW:w345:a3": "multi-weight ($k=3,4,5$)", "KLTC-MW:w2345:a3": "multi-weight ($k=2$--$5$)",
             "KLTC-MW:w345:a2": "multi-weight ($k=3,4,5$; 2 harmonics)", "KLTC-MW-nl:w345:a3": "multi-weight + collision net",
             "KLTC-MWR:w345:a3": "MW, rotation-invariant $K$",
             "KLTC-MWRK:w345:a3": "MW, rot.-inv.\\ $K$, exact kin.", "KLTC-MWRK:w2345:a3": "MW ($k=2$--$5$), rot.-inv.\\ $K$, exact kin.",
             "KLTC-MWRK:w3:a3": "single-weight, exact kinematics", "KLTC-MWRK-nl:w345:a3": "MW, rot.-inv., exact kin.\\ + coll.\\ net",
             "KLTC-MWRP:w345:a3": "MW, rot.-inv.\\ Euclidean PSD $K$", "KLTC-MWRP:w2345:a3": "MW ($k=2$--$5$), rot.-inv.\\ Euclidean PSD $K$",
             "KLTC-MWRKP:w345:a3": "MW, rot.-inv.\\ Eucl.\\ PSD $K$, exact kin.",
             "KLTC-MWGPK:w345:a3": "MW ($k=3$--$5$), Gram-PSD, exact kin.",
             "KLTC-MWGPMK:w345:a3": "MW ($k=3$--$5$), Gram-PSD + chem.\\ gate, exact kin.",
             "KLTC-MWGPM:w345:a3": "MW ($k=3$--$5$), Gram-PSD + chem.\\ gate, exact $\\bm c$",
             "KLTC-MWGPK:w2345:a3": "MW ($k=2$--$5$), Gram-PSD (exact kin.)",
             "KLTC-MWGPCK:w2345:a3": "MW ($k=2$--$5$), Gram-PSD + scalar chem.",
             "KLTC-MWGPMK:w2345:a3": "MW ($k=2$--$5$), Gram-PSD + mode chem.",
             "KLTC-MWGPM:w2345:a3": "MW ($k=2$--$5$), Gram-PSD + mode chem., exact $\\bm c$",
             "KLTC-MWRP:w2345:a3-aux0.3": "MW ($k=2$--$5$) dissip., moment-sup.", "KLTC-MWRP:w2345:a3-aux1": "MW ($k=2$--$5$) dissip., moment-sup.\\ (x3)",
             "KLTC-MWRP:w345:a3-aux0.3": "MW dissip., moment-sup.", "KLTC-MW:w345:a3-aux0.3": "multi-weight, moment-sup.",
             "KLTC-MWRKP:w2345:a3-aux0.3": "MW ($k=2$--$5$) dissip.\\ exact kin., moment-sup.", "GRU-g0": "GRU (with $g_0$)", "NODE-K-g0": "Neural ODE, kinetic units (with $g_0$)",
             "GRU": "GRU", "GRU-rate": "GRU (time-varying rates)", "GRU-K": "GRU (kinetic units)", "NODE": "Neural ODE", "LTC": "LTC (off-the-shelf)", "NODE-K": "Neural ODE, kinetic units",
             "LTC-K": "LTC, clock $\\tau_R$", "NODE-affine": "Control-affine Neural ODE", "KLTC-lin": "KLTC-lin", "KLTC": "KLTC", "KLTC-phys": "KLTC-phys"}
    # Collect concise exact divergence fractions for caption reporting
    div_notes = []
    sn = {"test_bjorken": "Bj.", "test_gubser": "Gub.", "test_synthetic": "rnd."}
    for r in rows:
        ds = [f"{sn[s]} {100*r[s][2]:.0f}\\%" for s in SETS if r[s][2] > 0]
        if ds:
            mname = names.get(r["model"], r["model"]).replace(" ($k=2$--$5$)", "")
            div_notes.append(f"{mname} ({', '.join(ds)})")
    div_txt = (" Diverged ($^\\dagger$): " + "; ".join(div_notes) + ".") if div_notes else ""
    caption = caption.rstrip().replace(" $^\\dagger$Some trajectories diverged and are excluded.", "")
    caption = caption + div_txt + " Bold: lowest mean error per column without divergence."
    best = {}
    for s in SETS:
        cand = [(r[s][0], i) for i, r in enumerate(rows) if r[s][2] == 0 and np.isfinite(r[s][0])]
        best[s] = min(cand)[1] if cand else None
    stretch = "0.86" if len(rows) >= 35 else "0.88"
    out = ["\\begin{table*}[tp]", "\\caption{" + caption + "}", "\\label{" + label + "}",
           f"\\begingroup\\footnotesize\\renewcommand{{\\arraystretch}}{{{stretch}}}",
           "\\begin{ruledtabular}", "\\begin{tabular}{lrrccc}",
           "Model & $n$ & params & Bjorken & Gubser & random \\\\ \\hline"]
    for i, r in enumerate(rows):
        cells = []
        for s in SETS:
            mu, sd, dv, _ = r[s]
            c = f"{1e3*mu:.2f}" + (f"({1e3*sd:.2f})" if r["seeds"] > 1 else "")
            if i == best[s]:
                c = "\\textbf{" + c + "}"
            if dv > 0:
                c += f"$^\\dagger$"
            cells.append(c)
        shade = "\\ours " if r["model"].startswith("KLTC") else ""
        out.append(shade + f"{names.get(r['model'], r['model'])} & {r['n'] if r['n'] else '--'} & {r['params']} & " + " & ".join(cells) + " \\\\")
    out += ["\\end{tabular}", "\\end{ruledtabular}", "\\endgroup", "\\end{table*}"]
    return "\n".join(out)


def fig_bars(rows):
    """Horizontal bars (legible labels): one panel per test set, models on a shared y axis."""
    rows = [r for r in rows if r["model"] != "NS"]
    labels = [f"{r['model']} (n={r['n']})" if r["model"].startswith(("KLTC", "RSH", "MLC", "NODE-affine")) else r["model"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 0.115 * len(rows) + 0.65), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, s, title in zip(axes, SETS, ["Bjorken (training)", "Gubser (unseen)", "random flows (unseen)"]):
        mu = np.array([r[s][0] for r in rows]); sd = np.array([r[s][1] for r in rows])
        ax.barh(y, mu, xerr=sd, color=[COLORS.get(r["model"], "k") for r in rows], capsize=1.3, height=0.74,
                error_kw=dict(lw=0.65, capthick=0.65))
        ax.set_xscale("log"); ax.set_title(title, fontsize=9); ax.grid(axis="y", alpha=0)
        ax.set_xlabel(r"RMSE of $\chi$"); ax.set_ylim(-0.7, len(rows) - 0.3)
    axes[0].set_yticks(y); axes[0].set_yticklabels(labels, fontsize=6.2)
    fig.tight_layout()
    save(fig, "rmse_bars")


def fig_traj(data, best):
    """Example trajectories: ground truth vs models, for Bjorken and Gubser."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    for row, s in enumerate(["test_bjorken", "test_gubser"]):
        d = data[s]
        rng = np.random.default_rng(3)
        idx = rng.choice(d["chi"].shape[0], 3, replace=False)
        x = d["s"]
        for col, i in enumerate(idx):
            ax = axes[row, col]
            ax.plot(x, 1 + 4 * d["chi"][i], "k-", lw=2.5, label="kinetic theory (exact)")
            for name, pred in best.items():
                p = pred[s + "/chi"][i]
                ax.plot(x, 1 + 4 * p, color=COLORS.get(name.split("_")[0], "k"), lw=1.3,
                        ls="--" if name.startswith(("NS", "MIS", "DNMR")) else "-", label=name.split("_")[0])
            ax.set_ylim(-0.1, 2.6)
            ax.set_xlabel(r"$\ln\tau$" if s == "test_bjorken" else r"$\rho$")
            ax.set_ylabel(r"$P_s/P$")
            ax.set_title(f"{'Bjorken' if row == 0 else 'Gubser'}  ξ0={d['xi0'][i]:.1f}, w0={d['w0'][i]:.2f}", fontsize=9)
            ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(f"{FIG}/trajectories.png", dpi=150)
    plt.close(fig)


def fig_neurons(runs):
    ns, mus, sds = [], [], []
    for (m, n), rs in sorted(runs.items(), key=lambda kv: kv[0][1] or 0):
        if m != "KLTC":
            continue
        v = np.array([[r["results"][s]["rmse_chi"] for s in SETS] for r in rs])
        ns.append(n); mus.append(v.mean(0)); sds.append(v.std(0))
    if not ns:
        return
    mus, sds = np.array(mus), np.array(sds)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for k, s in enumerate(SETS):
        ax.errorbar(ns, mus[:, k], sds[:, k], marker="o", capsize=3, label=s.replace("test_", ""))
    dn = runs.get(("DNMR", 1))
    if dn:
        for k, s in enumerate(SETS):
            ax.axhline(dn[0]["results"][s]["rmse_chi"], ls=":", color=f"C{k}", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("liquid neurons (kinetic LTC)")
    ax.set_ylabel(r"RMSE $\chi$")
    ax.set_title("dotted: DNMR hydro", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{FIG}/neurons.png", dpi=150)
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs("paper/tables", exist_ok=True)
    allmd = []
    for rundir, tag, title in ([("results/runs", "rta", r"RTA, constant $\eta/s$"),
                               ("results/runs_diff", "diff", "angular-diffusion kernel"),
                               ("results/runs_etaT", "etaT", r"RTA, $\eta/s(T)$"),
                               ("results/runs_nonrs", "nonrs", "RTA, non-RS initial states (trained on mixed RS/non-RS Bjorken)"),
                               ("results/runs_nonrs_fromRS", "nonrs_fromRS", "RTA, non-RS initial states (models trained on RS Bjorken only)"),
                               ("results/runs_coupled", "coupled", "non-diagonal nonlinear kernel"),
                               ("results/runs_llqcd", "llqcd", "leading-log QCD (Yang-Mills) kinetic theory"),
                               ("results/runs_llqcd_multigeom", "llqcd_multigeom", "leading-log QCD, trained on Bjorken + 48 random flows (Gubser unseen)")]
                              + [(d, os.path.basename(d)[5:], os.path.basename(d)[5:]) for d in sorted(glob.glob("results/runs_*"))
                                 if os.path.basename(d)[5:] not in ("diff", "etaT", "nonrs", "nonrs_fromRS", "coupled", "llqcd", "llqcd_multigeom")]):
        if not glob.glob(f"{rundir}/*.json"):
            continue
        md_, rows_ = table(load_runs(rundir))
        allmd.append(f"### {title}\n\n" + md_)
        anydiv = any(r[s][2] > 0 for r in rows_ for s in SETS)
        trained = ("" if "multigeom" in tag else " All learned models trained on Bjorken flow only.")
        cap = (f"RMSE of $\\chi$ ($\\times10^{{-3}}$; mean (std) over seeds), {title}.{trained} "
               "RSH: untrained RS-closed hierarchy (zero trainable parameters)."
               + (" $^\\dagger$Some trajectories diverged and are excluded." if anydiv else ""))
        open(f"paper/tables/{tag}.tex", "w").write(latex_table(rows_, f"tab:{tag}", cap) + "\n")
    open("results/results_table.md", "w").write("\n\n".join(allmd) + "\n")
    print("\n\n".join(allmd))
    runs = load_runs()
    md, rows = table(runs)
    fig_bars(rows)
    fig_neurons(runs)
    data = load_all("results/dataset.npz")
    best = {}
    for name in ["DNMR", "NODE-K", "LTC", "KLTC"]:
        cands = [(m, n, r) for (m, n), rs in runs.items() if m == name for r in rs]
        if not cands:
            continue
        m, n, r = min(cands, key=lambda c: c[2]["results"]["test_bjorken"]["rmse_chi"] if name != "KLTC" or c[1] == 3 else 9)
        f = f"{RUNS}/{m}_n{n}_s{r['seed']}_pred.npz"
        if os.path.exists(f):
            best[f"{m}_n{n}"] = dict(np.load(f))
    fig_traj(data, best)


if __name__ == "__main__":
    main()
