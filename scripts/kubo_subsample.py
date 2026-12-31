"""Finite-sample training-set uncertainty on Kubo tau_pi T/(eta/s) and Gubser/random RMSE.

Trains headline physically-consistent models on 5 independent 80% subsamples (154 of 192 trajectories)
of the leading-log QCD Bjorken training set and reports the mean and std across training subsamples.
Writes results/kubo_subsample.json.
"""
import json, os, sys
import numpy as np
import jax
import jax.numpy as jnp
import optax

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from lnnqgp.data import load_all
from lnnqgp.data_llqcd import ETA_S_LL
from lnnqgp.models import build, simulate
import network_response as nr


def train_sub(sets, model_name, n, sub_seed, epochs=3000):
    KEYS = ("chi", "lneps", "a", "ath", "asg")
    def to_j(d):
        out = {k: jnp.asarray(d[k], dtype=jnp.float32) for k in KEYS}
        for e in ("g0", "mw0"):
            if e in d:
                out[e] = jnp.asarray(d[e], dtype=jnp.float32)
        return out
    tr_full = sets["train"]
    rng = np.random.default_rng(1000 + sub_seed)
    n_tot = tr_full["chi"].shape[0]
    keep = rng.choice(n_tot, int(round(0.8 * n_tot)), replace=False)
    tr = to_j({k: (v[keep] if v.ndim >= 1 and v.shape[0] == n_tot else v) for k, v in tr_full.items()})
    va = to_j(sets["val"])

    model = build(model_name, n)
    params = model.init(jax.random.PRNGKey(sub_seed))
    def loss_fn(p, b):
        cp, lp = simulate(model, p, b, ETA_S_LL)
        return jnp.mean((cp - b["chi"]) ** 2) / 0.01 + jnp.mean((lp - b["lneps"]) ** 2) * 0.1 + model.reg(p)

    sched = optax.cosine_decay_schedule(3e-3, epochs, alpha=0.02)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    state = opt.init(params)

    @jax.jit
    def step(p, st, b):
        l, g = jax.value_and_grad(loss_fn)(p, b)
        ok = jnp.isfinite(l) & jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(g)]))
        g = jax.tree_util.tree_map(lambda x: jnp.where(ok, x, 0.0), g)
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

    out = {}
    for k in ("test_bjorken", "test_gubser", "test_synthetic"):
        b = to_j(sets[k])
        cp, _ = simulate(model, best_p, b, ETA_S_LL)
        out[k] = float(np.sqrt(np.mean((np.asarray(cp) - np.asarray(b["chi"])) ** 2))) * 1e3

    jax.config.update("jax_enable_x64", True)
    p64 = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x), dtype=jnp.float64), best_p)
    r = nr.run(model, p64, ETA_S_LL)
    jax.config.update("jax_enable_x64", False)
    out.update(eta_s=r["eta_s"], ratio=r["ratio"], G2_min_rel=r["G2_min_rel"],
               eta_s_src=r.get("eta_s_src"), ratio_src=r.get("ratio_src"),
               G2_src_min_rel=r.get("G2_src_min_rel"))
    return out


if __name__ == "__main__":
    sets = load_all("results/dataset_llqcd.npz")
    models = [
        ("KLTC-C-sym-fixcW", 5),
        ("KLTC-C-sym-fixc", 5),
        ("KLTC-MWGPMK:w2345:a3", None),
        ("KLTC-MWGPM:w2345:a3", None),
    ]
    res = {}
    for name, n in models:
        runs = [train_sub(sets, name, n, s) for s in range(5)]
        key = f"{name}_n{n}" if n else name
        rat = [r["ratio_src"] if r["ratio_src"] is not None else r["ratio"] for r in runs]
        es = [r["eta_s_src"] if r["eta_s_src"] is not None else r["eta_s"] for r in runs]
        gub = [r["test_gubser"] for r in runs]
        rnd = [r["test_synthetic"] for r in runs]
        res[key] = dict(runs=runs,
                        ratio_mean=float(np.mean(rat)), ratio_std=float(np.std(rat)),
                        eta_s_mean=float(np.mean(es)), eta_s_std=float(np.std(es)),
                        gubser_mean=float(np.mean(gub)), gubser_std=float(np.std(gub)),
                        random_mean=float(np.mean(rnd)), random_std=float(np.std(rnd)))
        print(f"{key:25s}: Gubser={np.mean(gub):.2f}+-{np.std(gub):.2f}, random={np.mean(rnd):.2f}+-{np.std(rnd):.2f}, "
              f"eta/s={np.mean(es):.4f}+-{np.std(es):.4f}, ratio={np.mean(rat):.2f}+-{np.std(rat):.2f}", flush=True)
    json.dump(res, open("results/kubo_subsample.json", "w"), indent=1)
