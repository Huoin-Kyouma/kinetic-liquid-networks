"""Appendix table: constraint-by-constraint ablation assembled from existing runs (settings (a) and (e))."""
import glob, json
import numpy as np


def cell(d, m, key):
    """(text, mean or None if missing/diverged)"""
    v = [json.load(open(f))["results"][key] for f in glob.glob(f"results/{d}/{m}_s*.json")]
    if not v:
        return "--", None
    x = np.array([r["rmse_chi"] for r in v]) * 1e3
    div = np.mean([r["frac_diverged"] for r in v])
    s = f"{x.mean():.2f}" if len(x) == 1 else f"{x.mean():.2f}({x.std():.2f})"
    return s + ("$^\\dagger$" if div > 0 else ""), (None if div > 0 else float(x.mean()))


ROWS = [  # (what is changed, label, model tag)
    ("none (reference)", "minimal network, $n=3$", "KLTC-phys-lin_n3"),
    ("exact kinematics $(\\bm c, W)$ fixed", "minimal network, exact kin., $n=3$", "KLTC-phys-lin-fixcW_n3"),
    ("$\\sigma$-gated MLP added (L2-regularised)", "KLTC-phys, $n=3$", "KLTC-phys_n3"),
    ("$\\sigma$-gated MLP, weak regularisation", "KLTC-phys, weak reg., $n=3$", "KLTC-phys-wr_n3"),
    ("no learning", "RS-closed hierarchy, $n=3$ (untrained)", "RSH_n3"),
    ("no physics initialisation, no closure", "KLTC, random init., linear, $n=3$", "KLTC-lin_n3"),
    ("no physics initialisation, no closure", "KLTC, random init., MLP, $n=3$", "KLTC_n3"),
    ("control-affine MLP, no kinetics", "control-affine neural ODE, $n=3$", "NODE-affine_n3"),
    ("control-affine MLP, no kinetics", "control-affine neural ODE, $n=8$", "NODE-affine_n8"),
    ("fixed collision term, learned closure", "learned closure, $n=3$", "MLC_n3"),
    ("learned $\\sigma$-independent collision matrix", "linear collision matrix, $n=3$", "KLTC-C-lin_n3"),
    ("symmetric PSD $K$, exact kinematics", "sym.\\ PSD $K$, exact kin., $n=3$", "KLTC-C-sym-fixcW_n3"),
    ("$\\sigma$ as generic input, clock $\\tau_R$", "neural ODE, kinetic units", "NODE-K_n8"),
    ("$\\sigma$ as generic input, clock $\\tau_R$", "LTC, physical clock", "LTC-K_n8"),
    ("$\\sigma$ as generic input", "neural ODE", "NODE_n8"),
    ("$\\sigma$ as generic input", "off-the-shelf LTC", "LTC_n8"),
    ("$\\sigma$ generic (step-scaled)", "GRU", "GRU_n32"),
    ("$\\sigma$ generic (time-varying rates)", "GRU (time-varying rates)", "GRU-rate_n32"),
    ("$\\sigma$ generic (kinetic units)", "GRU (kinetic units)", "GRU-K_n32"),
]
table = [(what, lab, m, [cell("runs", m, "test_gubser"), cell("runs", m, "test_synthetic"),
                         cell("runs_coupled", m, "test_gubser")]) for what, lab, m in ROWS]
any_div = any("^\\dagger" in x[0] for _, _, _, c in table for x in c)
lines = [r"\begin{table*}[tp]",
         r"\caption{Constraint-by-constraint ablation, assembled from the runs of Tables~\ref{tab:rta} and~\ref{tab:coupled}: "
         r"RMSE of $\chi$ ($\times10^{-3}$, mean (std) over seeds) on unseen Gubser and random flows for setting (a) "
         r"and on Gubser flow for the non-diagonal, nonlinear kernel of setting (e). Every row shares the exact energy "
         r"equation, temperature feedback and integrator, which therefore cannot be ablated; ``--'' marks combinations "
         r"not run." + (r" $^\dagger$Some trajectories diverged and are excluded." if any_div else "") + "}",
         r"\label{tab:ablation}", r"\begingroup\footnotesize\begin{ruledtabular}", r"\begin{tabular}{llccc}",
         r"Change relative to the minimal network & Model & (a) Gubser & (a) random & (e) Gubser \\ \hline"]
for j in range(3):
    vals = [(c[j][1], i) for i, (_, _, _, c) in enumerate(table) if c[j][1] is not None]
    i0 = min(vals)[1]
    table[i0][3][j] = ("\\textbf{" + table[i0][3][j][0] + "}", table[i0][3][j][1])
for what, lab, m, c in table:
    shade = "\\ours " if m.startswith("KLTC") else ""
    lines.append(shade + f"{what} & {lab} & " + " & ".join(x[0] for x in c) + " \\\\")
lines += [r"\end{tabular}", r"\end{ruledtabular}\endgroup", r"\end{table*}"]
open("paper/tables/ablation.tex", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
