"""Main-text summary table for leading-log QCD (Bjorken training; one row with static data added)."""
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

S = json.load(open("results/network_response.json"))["summary"]
EX = json.load(open("results/linear_response.json"))["40x16"]
# Every learned architecture at the number of neurons selected by Bjorken validation (scripts/selection.py);
# the other sizes are in the appendix tables.
ROWS = [("runs_llqcd", "bjorken", "DNMR_n1", "DNMR", False),
        ("runs_llqcd", "bjorken", "TOH_n1", "third-order hydro", False),
        ("runs_llqcd", "bjorken", "aHydro_n1", "anisotropic hydro", False),
        ("runs_llqcd", "bjorken", "RSH_n3", "RS-closed hierarchy, $n=3$", False),
        ("runs_llqcd", "bjorken", "MLC_n3", "learned closure, $n=3$", False),
        ("runs_llqcd", "bjorken", "GRU_n32", "GRU", False),
        ("runs_llqcd", "bjorken", "GRU-rate_n32", "GRU (time-varying rates)", False),
        ("runs_llqcd", "bjorken", "NODE-affine_n3", "control-affine NODE, $n=3$", False),
        ("runs_llqcd", "bjorken", "KLTC-phys-lin_n3", "minimal network, $n=3$", True),
        ("runs_llqcd", "bjorken", "KLTC-C-lin_n5", "linear $K$, $n=5$", True),
        ("runs_llqcd", "bjorken", "KLTC-C-sym_n5", "symmetric $K$, $n=5$ (learned kin.)", True),
        ("runs_llqcd", "bjorken", "KLTC-C-sym-fixcW_n5", "symmetric $K$, $n=5$ (exact kin.)", True),
        ("runs_llqcd", "bjorken", "KLTC-C_n5", "collision network, $n=5$", True),
        ("runs_llqcd", "bjorken", "KLTC-MW-w2345-a3_n15", "multi-weight ($k=2$--$5$, unconstr.)", True),
        ("runs_llqcd", "bjorken", "KLTC-MWGPK-w2345-a3_n15", "MW Gram-PSD (exact kin.)", True),
        ("runs_llqcd", "bjorken", "KLTC-MWGPCK-w2345-a3_n15", "MW Gram-PSD + scalar chem.", True),
        ("runs_llqcd", "bjorken", "KLTC-MWGPMK-w2345-a3_n15", "MW Gram-PSD + mode chem.", True),
        ("runs_llqcd_static", "bjorken+static", "KLTC-C-sym-fixcW_n5", "symmetric $K$, $n=5$ (exact kin.), + static", True)]


def runs(d, m):
    return [json.load(open(f)) for f in glob.glob(f"results/{d}/{m}_s*.json")]


def err(rs, key):
    x = np.array([r["results"][key]["rmse_chi"] for r in rs]) * 1e3
    return x.mean(), x.std(), len(x)


table = []
for d, lab, m, name, ours in ROWS:
    rs = runs(d, m)
    params = 0 if m.startswith(("RSH", "DNMR", "TOH", "aHydro")) else rs[0]["params"]
    if m.startswith("KLTC"):
        params = free_params(m)                                # independent parameters (masked entries not counted)
    g, r = err(rs, "test_gubser"), err(rs, "test_synthetic")
    resp = S.get(f"{lab}|{m}")
    eta_val = None if resp is None else (resp["eta_s_src"][0] if resp.get("eta_s_src") is not None else resp["eta_s"][0])
    rat_val = None if resp is None else (resp["ratio_src"] if resp.get("ratio_src") is not None else resp["ratio"])
    table.append(dict(name=name, ours=ours, params=params, g=g, r=r, eta=eta_val, ratio=rat_val))


def fmt(t):
    mu, sd, n = t
    return f"{mu:.1f}" if n == 1 or sd < 0.05 else f"{mu:.1f}({sd:.1f})"


bg = min(range(len(table)), key=lambda i: table[i]["g"][0])
br = min(range(len(table)), key=lambda i: table[i]["r"][0])
lrn = [i for i, t in enumerate(table) if t["ours"] and t["ratio"] is not None]
bt = min(lrn, key=lambda i: abs(table[i]["ratio"][0] - EX["tau_pi_T_over_eta_s"]))
B = lambda s, c: "\\textbf{" + s + "}" if c else s
lines = [r"\begin{table*}[t]",
         r"\caption{Leading-log QCD, trained on Bjorken flow: RMSE of $\chi$ ($\times10^{-3}$, mean (std) over seeds) on "
         r"unseen Gubser and random flows, and $\tau_\pi T/(\eta/s)$ from the exact shear-impulse response, "
         r"Eq.~\eqref{eq:G_src} (exact $6.32$; single-rate models give $5$). Learned models are shown at their "
         r"Bjorken-validation size alongside the 15-parameter exact-kinematics symmetric network and Gram-metric "
         r"multi-weight ($k=2$--$5$) variants. Last row adds static relaxation (Appendix~\ref{sec:static}). Bold: "
         r"lowest error per column and learned $\tau_\pi$ closest to exact. Complete results in Tables~\ref{tab:llqcd} "
         r"and~\ref{tab:llqcd_response}.}",
         r"\label{tab:llqcd_main}",
         r"\begingroup\footnotesize\renewcommand{\arraystretch}{0.95}\begin{ruledtabular}", r"\begin{tabular}{lrccc}",
         r"Model & params & Gubser & random & $\tau_\pi T/(\eta/s)$ \\ \hline"]
for i, t in enumerate(table):
    if t["ratio"] is None:
        rat = "--"
    else:
        ra, rsd = t["ratio"]
        rat = f"{ra:.2f}" if rsd < 0.005 else (f"{ra:.2f}({rsd:.2f})" if abs(ra) < 100 else f"${ra:.0f}$")
    lines.append(("\\ours " if t["ours"] else "") + f"{t['name']} & {t['params']} & {B(fmt(t['g']), i == bg)} & "
                 f"{B(fmt(t['r']), i == br)} & {B(rat, i == bt)} \\\\")
lines += [r"\end{tabular}", r"\end{ruledtabular}\endgroup", r"\end{table*}"]
open("paper/tables/llqcd_main.tex", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
