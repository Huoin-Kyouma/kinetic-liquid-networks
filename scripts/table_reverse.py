"""Appendix table: reverse transfer (train and select on Gubser flow), with the forward-direction error for comparison."""
import glob, json
import numpy as np
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def free_params(tag):
    """Independent trainable parameters of a run tag such as 'KLTC-C-sym_n3' (masked entries not counted)."""
    import jax
    from lnnqgp.models import build, n_params
    import re
    name, n = tag.rsplit("_n", 1)
    if name.startswith("KLTC-MW"):                      # run tags use '-' where the model name uses ':'
        name = re.sub(r"-(w\d+)-(a\d+)$", r":\1:\2", name)
    return n_params(build(name, int(n)).init(jax.random.PRNGKey(0)))

BLOCKS = [("(a) relaxation time", "runs_rev", "runs",
           [("DNMR_n1", "DNMR"), ("TOH_n1", "third-order hydro"), ("aHydro_n1", "aHydro (RS closure)"),
            ("RSH_n3", "RS-closed hierarchy, $n=3$ (untrained)"), ("MLC_n3", "learned closure, $n=3$"), ("GRU_n32", "GRU"),
            ("KLTC-phys-lin_n2", "minimal network, $n=2$"), ("KLTC-phys-lin_n3", "minimal network, $n=3$")]),
          ("(e) non-diagonal kernel", "runs_coupled_rev", "runs_coupled",
           [("DNMR_n1", "DNMR"), ("TOH_n1", "third-order hydro"), ("aHydro_n1", "aHydro (RS closure)"),
            ("RSH_n3", "RS-closed hierarchy, $n=3$ (untrained)"), ("MLC_n3", "learned closure, $n=3$"), ("GRU_n32", "GRU"),
            ("KLTC-phys-lin_n3", "minimal network, $n=3$"), ("KLTC-C-lin_n3", "linear collision matrix, $n=3$"),
            ("KLTC-C-sym_n3", "symmetric PSD $K$, $n=3$")]),
          ("(f) leading-log QCD", "runs_llqcd_rev", "runs_llqcd",
           [("DNMR_n1", "DNMR"), ("TOH_n1", "third-order hydro"), ("aHydro_n1", "aHydro (RS closure)"),
            ("RSH_n3", "RS-closed hierarchy, $n=3$ (untrained)"), ("MLC_n3", "learned closure, $n=3$"), ("GRU_n32", "GRU"),
            ("KLTC-C-lin_n3", "linear collision matrix, $n=3$"), ("KLTC-C-sym_n3", "symmetric PSD $K$, $n=3$"),
            ("KLTC-C-sym-fixcW_n3", "sym.\\ PSD $K$, exact kin., $n=3$"),
            ("KLTC-C-sym_n5", "symmetric PSD $K$, $n=5$"),
            ("KLTC-C-sym-fixcW_n5", "sym.\\ PSD $K$, exact kin., $n=5$")])]
UNTRAINED = ("DNMR", "TOH", "aHydro", "RSH")


def stat(d, m, key):
    rs = [json.load(open(f)) for f in glob.glob(f"results/{d}/{m}_s*.json")]
    if not rs:
        return None
    x = np.array([r["results"][key]["rmse_chi"] for r in rs]) * 1e3
    div = np.mean([r["results"][key]["frac_diverged"] for r in rs])
    return x.mean(), x.std(), len(x), div, rs[0]["params"]


def txt(st, b=False):
    if st is None:
        return "--"
    mu, sd, n, div, _ = st
    d = 2 if mu < 10 else 1
    s = f"{mu:.{d}f}" if n == 1 else f"{mu:.{d}f}({sd:.{d}f})"
    s = "\\textbf{" + s + "}" if b else s
    return s + ("$^\\dagger$" if div > 0 else "")


lines = [r"\begin{table*}[tp]",
         r"\caption{Reverse transfer: models trained and selected on Gubser flow alone and tested on held-out Gubser "
         r"flow, unseen Bjorken flow and random flows. RMSE of $\chi$ ($\times10^{-3}$, mean (std) over seeds); the test sets "
         r"are those of the forward direction. The last column repeats, for comparison, the Gubser error of the same model "
         r"trained on Bjorken flow (Tables~\ref{tab:rta}, \ref{tab:coupled} and~\ref{tab:llqcd}); for untrained models the "
         r"two directions coincide. Bold: lowest mean error in each column and setting; ``--'': not run.}",
         r"\label{tab:reverse}", r"\begingroup\footnotesize\renewcommand{\arraystretch}{0.96}\begin{ruledtabular}", r"\begin{tabular}{llrcccc}",
         r" & & & \multicolumn{3}{c}{trained on Gubser} & trained on Bjorken \\ \cline{4-6}\cline{7-7}",
         r"Setting & Model & params & Gubser & Bjorken & random & Gubser \\ \hline"]
for title, rev, fwd, models in BLOCKS:
    rows = []
    for m, name in models:
        g, b, r = stat(rev, m, "test_gubser"), stat(rev, m, "test_bjorken"), stat(rev, m, "test_synthetic")
        f = stat(fwd, m, "test_gubser")
        if m.startswith(UNTRAINED):
            params = 0
        elif m.startswith("KLTC-C-sym"):
            params = free_params(m)                                # c, W and lower-triangular L only
        else:
            params = b[4]
        rows.append([m, name, params, g, b, r, f])
    best = {}
    for j in (3, 4, 5, 6):
        c = [(row[j][0], i) for i, row in enumerate(rows) if row[j] is not None and row[j][3] == 0]
        best[j] = min(c)[1]
    for i, row in enumerate(rows):
        shade = "\\ours " if row[0].startswith("KLTC") else ""
        cells = " & ".join(txt(row[j], best[j] == i) for j in (3, 4, 5, 6))
        lines.append(shade + f"{title if i == 0 else ''} & {row[1]} & {row[2]} & {cells} \\\\")
    lines.append(r"\hline")
lines[-1] = r"\end{tabular}"
lines += [r"\end{ruledtabular}\endgroup", r"\end{table*}"]
open("paper/tables/reverse.tex", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
