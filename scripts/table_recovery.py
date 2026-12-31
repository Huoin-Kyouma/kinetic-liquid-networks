"""Appendix table: global parameter recovery from perturbed initialisations and wrong assumed eta/s (L-BFGS-B)."""
import json

d = json.load(open("results/recovery_lbfgs.json"))

ROWS = [
    ("rta_n3_knownEta", "(a) RTA, $n=3$", "0.20 (exact)", "0.200", "1.000"),
    ("rta_n3_unknownEta2x", "(a) RTA, $n=3$", "0.40 ($2\\times$ wrong)", "0.200", "1.000"),
    ("diff_n2_knownEta", "(b) small-angle, $n=2$", "0.20 (exact)", "0.200", "0.300"),
    ("diff_n2_unknownEta2x", "(b) small-angle, $n=2$", "0.40 ($2\\times$ wrong)", "0.200", "0.300"),
    ("diff_n3_knownEta", "(b) small-angle, $n=3$", "0.20 (exact)", "0.200", "0.300"),
    ("diff_n3_unknownEta2x", "(b) small-angle, $n=3$", "0.40 ($2\\times$ wrong)", "0.200", "0.300"),
]

lines = [
    r"\begin{table*}[tp]",
    r"\caption{Global parameter recovery from strongly perturbed initialisations. Exact-kinematics minimal networks (\texttt{KLTC-phys-lin-fixcW}, $n$ parameters) are optimised with L-BFGS-B on Bjorken flow from five random initial leak factors $\kappa_\ell(0)\in[0.3,3.0]$, both with the exact $\eta/s=0.20$ and with an assumed $\eta/s_{\rm model}=0.40$ ($2\times$ wrong). Mean (std) over five independent starts: effective shear viscosity $\eta/s_{\rm eff}=\kappa_2\,\eta/s_{\rm model}$, non-hydrodynamic ratio $\kappa_4/\kappa_2$ (exact $1.000$ in RTA, $0.300$ in angular diffusion), and unseen Gubser RMSE ($\times10^{-3}$).}",
    r"\label{tab:recovery}",
    r"\begingroup\footnotesize\begin{ruledtabular}",
    r"\begin{tabular}{llcccc}",
    r"Setting & Assumed $\eta/s$ & Recovered $\eta/s_{\rm eff}$ & $\kappa_4/\kappa_2$ & Exact & Gubser ($\times10^{-3}$) \\ \hline",
]
for key, setting, assumed, ex_eta, ex_k in ROWS:
    v = d[key]
    em, es = v["eta_s"]
    km, ks = v["k4_k2"]
    gm, gs = v["gubser"]
    lines.append(f"{setting} & {assumed} & {em:.5f}({es:.5f}) & {km:.4f}({ks:.4f}) & {ex_k} & {gm:.3f}({gs:.3f}) \\\\")
lines += [r"\end{tabular}", r"\end{ruledtabular}\endgroup", r"\end{table*}"]
open("paper/tables/recovery.tex", "w").write("\n".join(lines) + "\n")
print("wrote paper/tables/recovery.tex")
