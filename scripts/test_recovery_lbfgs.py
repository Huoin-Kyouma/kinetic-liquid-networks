"""Check global identifiability of (eta/s, kappa_4) from perturbed initialisations using L-BFGS-B on Bjorken data."""
import json, os, sys
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from lnnqgp.data import load_all
from lnnqgp.models import build, simulate


def run_lbfgs(data_path, n, eta_assumed, seeds=5):
    sets = load_all(data_path)
    KEYS = ("chi", "lneps", "a", "ath", "asg")
    to_j = lambda d: {k: jnp.asarray(d[k], dtype=jnp.float32) for k in KEYS if k in d}
    tr, gb = to_j(sets["train"]), to_j(sets["test_gubser"])
    model = build("KLTC-phys-lin-fixcW", n)

    @jax.jit
    def val_and_grad(lk):
        def loss(x):
            cp, lp = simulate(model, {"log_kappa": x}, tr, eta_assumed)
            return jnp.mean((cp - tr["chi"]) ** 2) / 0.01 + jnp.mean((lp - tr["lneps"]) ** 2) * 0.1
        return jax.value_and_grad(loss)(lk)

    runs = []
    for s in range(seeds):
        rng = np.random.default_rng(100 + s)
        init_k = np.exp(rng.uniform(np.log(0.3), np.log(3.0), size=n))
        x0 = np.log(init_k)

        def fun(x):
            l, g = val_and_grad(jnp.asarray(x, dtype=jnp.float32))
            return float(l), np.asarray(g, dtype=np.float64)

        res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=[(-4.0, 4.0)] * n, options={"maxiter": 200, "ftol": 1e-12})
        kap = np.exp(res.x)
        cp, _ = simulate(model, {"log_kappa": jnp.asarray(res.x, dtype=jnp.float32)}, gb, eta_assumed)
        gub = float(np.sqrt(np.mean((np.asarray(cp) - np.asarray(gb["chi"])) ** 2))) * 1e3
        runs.append(dict(init_k=init_k.tolist(), kap=kap.tolist(), eta_s=float(kap[0] * eta_assumed),
                         k4_k2=float(kap[1] / kap[0]), gubser=gub, loss=float(res.fun), nit=int(res.nit)))
    return runs


if __name__ == "__main__":
    out = {}
    for lab, dp, n, ea in [
        ("rta_n3_knownEta", "results/dataset.npz", 3, 0.2),
        ("rta_n3_unknownEta2x", "results/dataset.npz", 3, 0.4),
        ("diff_n2_knownEta", "results/dataset_diff.npz", 2, 0.2),
        ("diff_n2_unknownEta2x", "results/dataset_diff.npz", 2, 0.4),
        ("diff_n3_knownEta", "results/dataset_diff.npz", 3, 0.2),
        ("diff_n3_unknownEta2x", "results/dataset_diff.npz", 3, 0.4),
    ]:
        rs = run_lbfgs(dp, n, ea, seeds=5)
        es = [r["eta_s"] for r in rs]; r4 = [r["k4_k2"] for r in rs]; gb = [r["gubser"] for r in rs]
        out[lab] = dict(runs=rs, eta_s=[float(np.mean(es)), float(np.std(es))],
                        k4_k2=[float(np.mean(r4)), float(np.std(r4))],
                        gubser=[float(np.mean(gb)), float(np.std(gb))])
        print(f"{lab:24s}: eta/s={np.mean(es):.5f}+-{np.std(es):.5f}, k4/k2={np.mean(r4):.4f}+-{np.std(r4):.4f}, "
              f"Gubser={np.mean(gb):.3f}+-{np.std(gb):.3f} (max_loss={max(r['loss'] for r in rs):.2e})", flush=True)
    json.dump(out, open("results/recovery_lbfgs.json", "w"), indent=1)
