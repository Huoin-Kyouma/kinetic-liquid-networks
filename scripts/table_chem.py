"""Sensitivity of setting (f) to the number-changing rate tau_chem (scripts/chem_sensitivity.sh):
headline transfer errors, validation-selected sizes, paired-bootstrap ratios to the best physics closure and the
Kubo ratio of the symmetric networks, for tau_chem/tau_R = 0.5, 1 (main text) and 2.
Writes paper/tables/llqcd_chem.tex and results/chem_sensitivity.json."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from selection import val_selected

SETS = [("0.5", "runs_llqcd_chem0.5"), ("1", "runs_llqcd"), ("2", "runs_llqcd_chem2")]
CLOSURES = ["DNMR_n1", "TOH_n1", "aHydro_n1", "RSH_n3"]
FAMILIES = [("MLC", "learned closure"), ("KLTC-phys-lin", "minimal network"), ("KLTC-C-lin", "linear $K$"),
            ("KLTC-C-sym", "sym.\\ $K$ (lrn.\\ kin.)"), ("KLTC-C-sym-fixcW", "sym.\\ $K$ (exact kin.)"), ("KLTC-C", "collision network"),
            ("KLTC-MW-w2345-a3", "multi-weight ($k=2$--$5$)"),
            ("KLTC-MWGPK-w2345-a3", "MW Gram-PSD"),
            ("KLTC-MWGPCK-w2345-a3", "MW Gram-PSD + sc.\\ chem."),
            ("KLTC-MWGPMK-w2345-a3", "MW Gram-PSD + mode chem."),
            ("GRU", "GRU")]
rng, B = np.random.default_rng(0), 4000


def runs(d, tag):
    return [json.load(open(f)) for f in sorted(glob.glob(f"results/{d}/{tag}_s*.json"))]


def mse(d, tag, key):
    return np.mean([np.asarray(r["results"][key]["per_traj_rmse"]) ** 2 for r in runs(d, tag)], 0)


def rmse(d, tag, key):
    vals = [r["results"][key]["rmse_chi"] for r in runs(d, tag) if np.isfinite(r["results"][key]["rmse_chi"])]
    return float(np.mean(vals)) * 1e3


def ratio_ci(d, a, b, key):
    ma, mb = mse(d, a, key), mse(d, b, key)
    idx = rng.integers(0, len(ma), (B, len(ma)))
    r = np.sqrt(mb[idx].mean(1) / ma[idx].mean(1))
    return float(np.sqrt(mb.mean() / ma.mean())), [float(x) for x in np.percentile(r, [2.5, 97.5])]


def kubo(d, tag):
    import jax, pickle
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import network_response as nr
    from lnnqgp.models import build
    from lnnqgp.data_llqcd import ETA_S_LL
    import re
    name, n = tag.rsplit("_n", 1)
    if name.startswith("KLTC-MW"):
        name = re.sub(r"-(w\d+)-(a\d+)$", r":\1:\2", name)
    out = []
    for f in sorted(glob.glob(f"results/{d}/{tag}_s*.pkl")):
        p = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(f, "rb")))
        out.append(nr.run(build(name, int(n)), p, ETA_S_LL))
    return float(np.mean([o.get("ratio_src", o["ratio"]) for o in out])), float(np.mean([o.get("eta_s_src", o["eta_s"]) for o in out])), float(min(o.get("G2_src_min_rel", o["G2_min_rel"]) for o in out))


res = {}
for c, d in SETS:
    if not glob.glob(f"results/{d}/*.json"):
        continue
    best = {k: min(CLOSURES, key=lambda t: rmse(d, t, k)) for k in ("test_gubser", "test_synthetic")}
    row = dict(closure={k: (best[k], rmse(d, best[k], k)) for k in best}, models={})
    for fam, lab in FAMILIES:
        n, tag = (32, "GRU_n32") if fam == "GRU" else val_selected(f"results/{d}", fam)
        if tag is None:
            continue
        m = dict(label=lab, tag=tag, n=n)
        for k in ("test_bjorken", "test_gubser", "test_synthetic"):
            m[k] = rmse(d, tag, k)
        for k in ("test_gubser", "test_synthetic"):
            m["ratio_" + k] = ratio_ci(d, tag, best[k], k)
        if fam in ("KLTC-C-sym", "KLTC-C-sym-fixcW", "KLTC-MWGPK-w2345-a3", "KLTC-MWGPCK-w2345-a3", "KLTC-MWGPMK-w2345-a3", "KLTC-MWGPM-w2345-a3"):
            m["kubo"] = kubo(d, tag)
        row["models"][fam] = m
    res[c] = row
    print(f"tau_chem/tau_R = {c}: best closure Gubser {row['closure']['test_gubser']}, random {row['closure']['test_synthetic']}")
    for fam, m in row["models"].items():
        g, gr = m["ratio_test_gubser"], m["ratio_test_synthetic"]
        print(f"   {fam:18s} n={m['n']:<3} Gubser {m['test_gubser']:7.2f}  x{g[0]:.2f} [{g[1][0]:.2f},{g[1][1]:.2f}]   random {m['test_synthetic']:7.2f}  x{gr[0]:.2f} [{gr[1][0]:.2f},{gr[1][1]:.2f}]"
              + (f"   tau_pi T/(eta/s)={m['kubo'][0]:.2f} eta/s={m['kubo'][1]:.3f} minG={m['kubo'][2]:+.1e}" if "kubo" in m else ""))
json.dump(res, open("results/chem_sensitivity.json", "w"), indent=1)

if len(res) == 3:
    cols = [c for c, _ in SETS]
    L = [r"\begin{table*}[tp]",
         r"\caption{Sensitivity of leading-log QCD to the rate of the number-changing processes, Eq.~\eqref{eq:chem}: "
         r"ratio of the RMSE of $\chi$ of the best physics closure to that of the model, with its 95\% paired bootstrap interval "
         r"over test trajectories, on unseen Gubser and random flows, for models trained on Bjorken flow with the number of "
         r"neurons selected by validation; $\tau_{\rm chem}/\tau_R=1$ is the main text. Values above 1 mean the model is "
         r"more accurate. First row: RMSE of the best physics closure ($\times10^{-3}$). Last two rows: $\tau_\pi T/(\eta/s)$ "
         r"from the exact shear-impulse response Eq.~\eqref{eq:G_src} (exact $6.32$).}",
         r"\label{tab:llqcd_chem}", r"\begingroup\footnotesize\begin{ruledtabular}", r"\begin{tabular}{l" + "cc" * 3 + "}",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{$\tau_{{\rm chem}}/\tau_R={c}$}}" for c in cols) + r" \\",
         "Model & " + " & ".join(["Gubser & random"] * 3) + r" \\ \hline"]
    L.append("best physics closure & " + " & ".join(f"{res[c]['closure']['test_gubser'][1]:.1f} & {res[c]['closure']['test_synthetic'][1]:.1f}" for c in cols) + r" \\")
    def cell(m, k):
        r = m["ratio_" + k]
        return f"{r[0]:.1f} [{r[1][0]:.1f}, {r[1][1]:.1f}]"
    for fam, lab in FAMILIES:
        if all(fam in res[c]["models"] for c in cols):
            L.append(("\\ours " if fam.startswith("KLTC") else "") + lab + " & " + " & ".join(
                cell(res[c]["models"][fam], "test_gubser") + " & " + cell(res[c]["models"][fam], "test_synthetic") for c in cols) + r" \\")
    L.append(r"$\tau_\pi T/(\eta/s)$, sym.\ $K$ (lrn.\ kin.) & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{res[c]['models']['KLTC-C-sym']['kubo'][0]:.2f}}}" for c in cols) + r" \\")
    if all("KLTC-C-sym-fixcW" in res[c]["models"] for c in cols):
        L.append(r"$\tau_\pi T/(\eta/s)$, sym.\ $K$ (exact kin.) & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{res[c]['models']['KLTC-C-sym-fixcW']['kubo'][0]:.2f}}}" for c in cols) + r" \\")
    L += [r"\end{tabular}", r"\end{ruledtabular}\endgroup", r"\end{table*}"]
    open("paper/tables/llqcd_chem.tex", "w").write("\n".join(L) + "\n")
    print("wrote paper/tables/llqcd_chem.tex")
