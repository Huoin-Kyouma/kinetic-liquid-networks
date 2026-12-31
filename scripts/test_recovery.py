"""Perturbed-initialization transport-coefficient recovery test (settings a & b).

Tests whether kinetic moment networks genuinely recover kappa_2, kappa_4 (and even unknown eta/s)
from Bjorken flow alone when initialised far from the true values:
  1. Perturbed kappa_l ~ LogUniform(0.3, 3.0) with true eta/s = 0.2 (5 seeds), for both
     KLTC-phys-lin-fixcW (exact kinematics, only n parameters) and KLTC-phys-lin (learned kinematics).
  2. Unknown eta/s test: nominal eta/s given to the network is 0.40 (2x too large!), with perturbed
     kappa_l ~ LogUniform(0.3, 3.0) -> network must converge to kappa_2 = 0.50 (so effective
     eta/s = kappa_2 * 0.40 = 0.20) and kappa_4 / kappa_2 = 1.0 (RTA) or 0.30 (small-angle).
Writes results/recovery_test.json.
"""
import json, os, sys
import numpy as np
import jax
import jax.numpy as jnp
import optax

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from lnnqgp.data import load_all
from lnnqgp.models import build, simulate


def train_perturbed(data_path, model_name, n, seed, eta_assumed=0.2, epochs=3000):
    sets = load_all(data_path)
    KEYS = ("chi", "lneps", "a", "ath", "asg")
    def to_j(d):
        out = {k: jnp.asarray(d[k], dtype=jnp.float32) for k in KEYS}
        if "g0" in d:
            out["g0"] = jnp.asarray(d["g0"], dtype=jnp.float32)
        return out
    tr, va = to_j(sets["train"]), to_j(sets["val"])
    model = build(model_name, n)
    params = model.init(jax.random.PRNGKey(seed))
    rng = np.random.default_rng(100 + seed)
    # Perturb log_kappa away from exact truth
    init_k = np.exp(rng.uniform(np.log(0.3), np.log(3.0), size=n))
    params["log_kappa"] = jnp.asarray(np.log(init_k), dtype=jnp.float32)

    def loss_fn(p, b):
        cp, lp = simulate(model, p, b, eta_assumed)
        return jnp.mean((cp - b["chi"]) ** 2) / 0.01 + jnp.mean((lp - b["lneps"]) ** 2) * 0.1

    sched = optax.cosine_decay_schedule(3e-3, epochs, alpha=0.02)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    state = opt.init(params)

    @jax.jit
    def step(p, st, b):
        l, g = jax.value_and_grad(loss_fn)(p, b)
        upd, st2 = opt.update(g, st, p)
        return optax.apply_updates(p, upd), st2, l

    val_fn = jax.jit(loss_fn)
    best, best_p = float("inf"), params
    ntr = tr["chi"].shape[0]
    for ep in range(epochs):
        idx = rng.choice(ntr, 64, replace=False)
        b = {k: v[idx] for k, v in tr.items()}
        params, state, _ = step(params, state, b)
        if ep % 50 == 0 or ep == epochs - 1:
            vl = float(val_fn(params, va))
            if np.isfinite(vl) and vl < best:
                best, best_p = vl, params

    kap = np.exp(np.asarray(best_p["log_kappa"], dtype=float))
    # Evaluate on Gubser
    gb = to_j(sets["test_gubser"])
    cp, _ = simulate(model, best_p, gb, eta_assumed)
    gub_rmse = float(np.sqrt(np.mean((np.asarray(cp) - np.asarray(gb["chi"])) ** 2))) * 1e3
    return dict(init_kappa=init_k.tolist(), learned_kappa=kap.tolist(),
                eta_s_recovered=float(kap[0] * eta_assumed),
                ratio_k4_k2=float(kap[1] / kap[0]),
                gubser_rmse_1e3=gub_rmse, best_val=best)


if __name__ == "__main__":
    results = {}
    configs = [
        ("rta_fixcW_n3_knownEta", "results/dataset.npz", "KLTC-phys-lin-fixcW", 3, 0.2),
        ("diff_fixcW_n2_knownEta", "results/dataset_diff.npz", "KLTC-phys-lin-fixcW", 2, 0.2),
        ("diff_fixcW_n3_knownEta", "results/dataset_diff.npz", "KLTC-phys-lin-fixcW", 3, 0.2),
        ("rta_fixcW_n3_unknownEta2x", "results/dataset.npz", "KLTC-phys-lin-fixcW", 3, 0.4),
        ("diff_fixcW_n2_unknownEta2x", "results/dataset_diff.npz", "KLTC-phys-lin-fixcW", 2, 0.4),
        ("diff_fixcW_n3_unknownEta2x", "results/dataset_diff.npz", "KLTC-phys-lin-fixcW", 3, 0.4),
        ("diff_freekin_n2_unknownEta2x", "results/dataset_diff.npz", "KLTC-phys-lin", 2, 0.4),
    ]
    for label, dpath, mname, n, eta_a in configs:
        runs = [train_perturbed(dpath, mname, n, s, eta_a) for s in range(5)]
        etas = [r["eta_s_recovered"] for r in runs]
        rats = [r["ratio_k4_k2"] for r in runs]
        gubs = [r["gubser_rmse_1e3"] for r in runs]
        results[label] = dict(runs=runs,
                              eta_s_mean=float(np.mean(etas)), eta_s_std=float(np.std(etas)),
                              ratio_k4_k2_mean=float(np.mean(rats)), ratio_k4_k2_std=float(np.std(rats)),
                              gubser_mean=float(np.mean(gubs)), gubser_std=float(np.std(gubs)))
        print(f"{label:30s}: eta/s={np.mean(etas):.4f}+-{np.std(etas):.4f} (true 0.2000), "
              f"k4/k2={np.mean(rats):.4f}+-{np.std(rats):.4f}, Gubser={np.mean(gubs):.3f}+-{np.std(gubs):.3f}", flush=True)
    json.dump(results, open("results/recovery_test.json", "w"), indent=1)
