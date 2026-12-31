"""Appendix table: zero-shot non-RS and non-thermal-occupancy leading-log QCD stress test."""
import json

d = json.load(open("results/llqcd_nonrs_eval.json"))

ROWS = [
    ("DNMR_n1", "DNMR", 0),
    ("TOH_n1", "third-order hydro", 0),
    ("aHydro_n1", "aHydro (RS closure)", 0),
    ("RSH_n3", "RSH, $n=3$ (untrained)", 0),
    ("MLC_n3", "learned closure, $n=3$", 1217),
    ("GRU_n32", "GRU", 3553),
    ("GRU-rate_n32", "GRU (time-varying rates)", 3553),
    ("GRU-K_n32", "GRU (kinetic units)", 3553),
    ("NODE-affine_n3", "control-affine neural ODE, $n=3$", 2632),
    ("NODE-affine_n8", "control-affine neural ODE, $n=8$", 3367),
    ("KLTC-C-lin_n5", "linear collision matrix $K$, $n=5$", 55),
    ("KLTC-C-sym_n5", "symmetric PSD $K$, $n=5$ (learned kin.)", 45),
    ("KLTC-C-sym-fixc_n5", "symmetric PSD $K$, $n=5$ (exact $\\bm c$)", 40),
    ("KLTC-C-sym-fixcW_n5", "symmetric PSD $K$, $n=5$ (exact kin.)", 15),
    ("KLTC-MW-w2345-a3_n15", "multi-weight ($k=2$--$5$, unconstrained)", 273),
    ("KLTC-MWGPK-w2345-a3_n15", "MW ($k=2$--$5$), Gram-PSD, exact kin.", 36),
    ("KLTC-MWGPCK-w2345-a3_n15", "MW ($k=2$--$5$), Gram-PSD + scalar chem.", 45),
    ("KLTC-MWGPMK-w2345-a3_n15", "MW ($k=2$--$5$), Gram-PSD + mode chem.", 72),
    ("KLTC-MWGPM-w2345-a3_n15", "MW ($k=2$--$5$), Gram-PSD + mode chem., exact $\\bm c$", 108),
]

def fmt(v, bold=False):
    s = f"{v['mean']:.2f}" if v["seeds"] == 1 else f"{v['mean']:.2f}({v['std']:.2f})"
    return f"\\textbf{{{s}}}" if bold else s

bb = min(d[k]["test_bjorken"]["mean"] for k, _, _ in ROWS if k in d)
bg = min(d[k]["test_gubser"]["mean"] for k, _, _ in ROWS if k in d)

lines = [
    r"\begin{table*}[tp]",
    r"\caption{Zero-shot out-of-distribution initial-state stress test in leading-log QCD: RMSE of $\chi$ ($\times10^{-3}$, mean (std) over seeds) for models trained exclusively on Romatschke--Strickland, thermal-occupancy ($r_2(0)=0$) Bjorken trajectories and evaluated without retraining on 24 Bjorken and 24 Gubser trajectories initialised with bimodal/ring angular profiles and over-/under-occupied Bose--Einstein spectra ($r_2(0)\in[-0.30,0.13]$). Zero trajectories diverged for any model. Bold: lowest mean error per column.}",
    r"\label{tab:llqcd_nonrs}",
    r"\begingroup\footnotesize\begin{ruledtabular}",
    r"\begin{tabular}{lrcc}",
    r"Model & params & non-RS Bjorken & non-RS Gubser \\ \hline",
]
for k, lab, p in ROWS:
    if k not in d:
        continue
    vb, vg = d[k]["test_bjorken"], d[k]["test_gubser"]
    shade = r"\ours " if k.startswith("KLTC") else ""
    lines.append(shade + f"{lab} & {p} & {fmt(vb, abs(vb['mean']-bb)<1e-9)} & {fmt(vg, abs(vg['mean']-bg)<1e-9)} \\\\")
lines += [r"\end{tabular}", r"\end{ruledtabular}\endgroup", r"\end{table*}"]
open("paper/tables/llqcd_nonrs.tex", "w").write("\n".join(lines) + "\n")
print("wrote paper/tables/llqcd_nonrs.tex")
