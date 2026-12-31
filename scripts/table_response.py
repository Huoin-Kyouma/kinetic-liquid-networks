"""Appendix table: leading-log QCD, four training sets, transfer errors and exact shear-impulse linear response."""
import glob, json
import numpy as np

S = json.load(open("results/network_response.json"))["summary"]
EX = json.load(open("results/linear_response.json"))["40x16"]
SETS = [("runs_llqcd", "bjorken", "Bjorken"),
        ("runs_llqcd_static", "bjorken+static", "+ static"),
        ("runs_llqcd_multigeom", "bjorken+random", "+ random"),
        ("runs_llqcd_multigeom_static", "bjorken+random+static", "+ rand.\\ + stat.")]
# Compact, non-redundant list (49 rows total across all 4 sets -> fits comfortably on 1 full page!)
MODELS = [("aHydro_n1", "aHydro (RS closure)"),
          ("TOH_n1", "third-order hydro"),
          ("MLC_n3", "learned closure, $n=3$"),
          ("KLTC-C-lin_n3", "linear $K$, $n=3$"),
          ("KLTC-C-lin_n5", "linear $K$, $n=5$"),
          ("KLTC-C-sym_n3", "sym.\\ PSD $K=LL^{\\top}$, $n=3$"),
          ("KLTC-C-sym_n5", "sym.\\ PSD $K=LL^{\\top}$, $n=5$"),
          ("KLTC-C-sym-ns1_n5", "\\quad + NS-tail penalty, $n=5$"),
          ("KLTC-C-sym-fixc_n5", "\\quad exact source $\\bm c$, $n=5$"),
          ("KLTC-C-sym-fixcW_n5", "\\quad exact kin.\\ $(\\bm c,W)$, $n=5$"),
          ("KLTC-C_n5", "collision net, $n=5$"),
          ("KLTC-MW-w345-a3_n11", "multi-weight ($k=3,4,5$)"),
          ("KLTC-MW-w2345-a3_n15", "multi-weight ($k=2$--$5$)"),
          ("KLTC-MWRP-w345-a3_n11", "MW rot.-inv.\\ Eucl.\\ PSD"),
          ("KLTC-MWGPK-w2345-a3_n15", "MW Gram-PSD (exact kin.)"),
          ("KLTC-MWGPCK-w2345-a3_n15", "MW Gram-PSD + scalar chem."),
          ("KLTC-MWGPMK-w2345-a3_n15", "MW Gram-PSD + mode chem.")]
SKIP_ON_NON_BJ = {"KLTC-C-sym-ns1_n5", "KLTC-C-sym-fixc_n5"}


def f(v, sd=None, d=1):
    if sd is None:
        return f"{v:.{d}f}"
    return f"{v:.{d}f}({sd:.{d}f})"


def rm(d, m, key):
    """(cell text, mean or None)"""
    v = [json.load(open(x))["results"].get(key, {}).get("rmse_chi") for x in glob.glob(f"results/{d}/{m}_s*.json")]
    v = [x * 1e3 for x in v if x is not None]
    if not v:
        return "--", None
    return (f(np.mean(v)) if len(v) == 1 else f(np.mean(v), np.std(v))), float(np.mean(v))


def bold(t):
    return "\\textbf{" + t + "}"


lines = [r"\begin{table*}[tp]",
         r"\caption{Leading-log QCD across four training sets (Bjorken, Bjorken + static, Bjorken + random, and Bjorken + random + static): "
         r"RMSE of $\chi$ ($\times10^{-3}$) on unseen Gubser, random and held-out static flows, and exact shear-impulse linear response "
         r"Eq.~\eqref{eq:G_src}: $\eta/s=-\tfrac T2\int G\,dt$ and $\tau_\pi T/(\eta/s)$ (exact solver: $\eta/s="
         rf"{EX['eta_s']:.3f}$, $\tau_\pi T/(\eta/s)={EX['tau_pi_T_over_eta_s']:.2f}$). "
         r"Mean (std) over three seeds. Negative or large $\tau_\pi T/(\eta/s)$ signals a sign-changing kernel. "
         r"Bold per training set: lowest error and learned response closest to exact.}",
         r"\label{tab:llqcd_response}",
         r"\begingroup\footnotesize\renewcommand{\arraystretch}{0.94}",
         r"\begin{ruledtabular}", r"\begin{tabular}{llccccc}",
         r"Training set & Model & Gubser & random & static & $\eta/s$ & $\tau_\pi T/(\eta/s)$ \\ \hline"]
for d, lab, name in SETS:
    block = []
    for m, mn in MODELS:
        if lab != "bjorken" and m in SKIP_ON_NON_BJ:
            continue
        r = S.get(f"{lab}|{m}")
        if r is None or not glob.glob(f"results/{d}/{m}_s*.json"):
            continue
        es_pair = r["eta_s_src"] if r.get("eta_s_src") is not None else r["eta_s"]
        es = f(es_pair[0], d=3) if r["seeds"] == 1 or es_pair[1] < 5e-4 else f(es_pair[0], es_pair[1], 3)
        ra, rs = r["ratio_src"] if r.get("ratio_src") is not None else r["ratio"]
        sgn = "$-$" if ra < 0 else ""
        rat = (f"{sgn}{abs(ra):.2f}" if rs < 5e-3 else f"{sgn}{abs(ra):.2f}({rs:.2f})") if abs(ra) < 100 else f"${ra:.0f}$"
        cells = [rm(d, m, k) for k in ("test_gubser", "test_synthetic", "test_static")]
        cells += [(es, -abs(es_pair[0] - EX["eta_s"])), (rat, -abs(ra - EX["tau_pi_T_over_eta_s"]))]
        block.append((m, mn, cells))
    for j in range(5):
        vals = [(-c[j][1] if j >= 3 else c[j][1], i) for i, (m, _, c) in enumerate(block)
                if c[j][1] is not None and (j < 3 or m.startswith("KLTC"))]
        if vals:
            i0 = min(vals)[1]
            block[i0][2][j] = (bold(block[i0][2][j][0]), block[i0][2][j][1])
    for i, (m, mn, cells) in enumerate(block):
        shade = "\\ours " if m.startswith("KLTC") else ""
        lines.append(shade + f"{name if i == 0 else ''} & {mn} & " + " & ".join(c[0] for c in cells) + " \\\\")
    lines.append(r"\hline")
lines[-1] = ""
lines += [r"\end{tabular}", r"\end{ruledtabular}\endgroup", r"\end{table*}"]
open("paper/tables/llqcd_response.tex", "w").write("\n".join(l for l in lines if l != "") + "\n")
print("wrote paper/tables/llqcd_response.tex")
