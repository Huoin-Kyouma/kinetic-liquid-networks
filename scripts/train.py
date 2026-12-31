"""Train one closure on Bjorken data only; evaluate on all test sets.

Model selection uses the Bjorken validation set only - Gubser and random
flows are never seen during training or model selection.

usage: python scripts/train.py --model KLTC --n 3 --seed 0 --epochs 3000
"""
import argparse
import json
import os
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lnnqgp.data import load_all  # noqa: E402
from lnnqgp.models import build, n_params, simulate  # noqa: E402

TEST_SETS = ["test_bjorken", "test_gubser", "test_synthetic"]
KEYS = ("chi", "lneps", "a", "ath", "asg")


def to_j(d):
    out = {k: jnp.asarray(d[k], dtype=jnp.float32) for k in KEYS}
    for extra in ("g0", "mw0", "mw"):
        if extra in d:
            out[extra] = jnp.asarray(d[extra], dtype=jnp.float32)
    return out


def ns_penalty(model, params):
    """Navier--Stokes tail of a collision network: for slow gradients dh/dt -> 0 gives
    chi -> tau_R sigma (K^{-1} c)_0, whereas kinetic theory with the calibrated eta/s gives -0.4 tau_R sigma.
    Penalising the relative mismatch pins the network's shear viscosity to the late-time tail."""
    K = model.kmat(params)
    v = jnp.linalg.solve(K, model.source(params))
    return (v[0] / (-0.4) - 1.0) ** 2


def make_loss(model, eta, aux=0.0, ns=0.0):
    """chi + ln eps loss; with aux > 0 (multi-weight models, data with moment series 'mw')
    the hidden neurons are also supervised on their physical moments (training only)."""
    tmap = getattr(model, "tmap", None)

    def loss(params, b):
        if aux > 0 and tmap is not None and "mw" in b:
            chi_p, le_p, hs = simulate(model, params, b, eta, return_h=True)
            idx = [t[0] for t in tmap if t[0] != 0]
            tgt = jnp.stack([b["mw"][:, :, t[1], t[2]] for t in tmap if t[0] != 0], -1)
            la = aux * jnp.mean((hs[:, :, jnp.asarray(idx)] - tgt) ** 2) / 0.01
        else:
            chi_p, le_p = simulate(model, params, b, eta)
            la = 0.0
        lc = jnp.mean((chi_p - b["chi"]) ** 2) / 0.01
        le = jnp.mean((le_p - b["lneps"]) ** 2) * 0.1
        lns = ns * ns_penalty(model, params) if (ns > 0 and hasattr(model, "kmat")) else 0.0
        return lc + le + la + lns + model.reg(params)
    return loss


def evaluate(model, params, sets, eta="const"):
    sim = jax.jit(lambda p, b: simulate(model, p, b, eta))
    out, preds = {}, {}
    for name in TEST_SETS + [n for n in ("test_static",) if n in sets]:
        b = to_j(sets[name])
        chi_p, le_p = map(np.asarray, sim(params, b))
        chi, le = np.asarray(b["chi"]), np.asarray(b["lneps"])
        bad = ~np.isfinite(chi_p).all(1) | ~np.isfinite(le_p).all(1) | (np.abs(np.nan_to_num(chi_p, nan=9)) > 2).any(1)
        good = ~bad
        err, lerr = (chi_p - chi)[good], (le_p - le)[good]
        if good.any():
            cg = chi_p[good]
            exc = np.maximum(np.maximum(0.0, -0.25 - cg.min(1)), np.maximum(0.0, cg.max(1) - 0.5))
            frac_bv, max_exc = float((exc > 1e-6).mean()), float(exc.max())
        else:
            frac_bv, max_exc = 1.0, float("nan")
        out[name] = dict(
            rmse_chi=float(np.sqrt(np.mean(err**2))) if good.any() else float("nan"),
            max_chi=float(np.abs(err).max()) if good.any() else float("nan"),
            rmse_lneps=float(np.sqrt(np.mean(lerr**2))) if good.any() else float("nan"),
            frac_diverged=float(bad.mean()),
            frac_bound_viol=frac_bv,
            max_bound_exc=max_exc,
            per_traj_rmse=np.nan_to_num(np.sqrt(np.mean((chi_p - chi) ** 2, 1)), nan=9.9).tolist(),
        )
        preds[name] = dict(chi=chi_p, lneps=le_p)
    return out, preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--data", default="results/dataset.npz")
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--eta", default="const", help="const | T  (eta/s used for tau_R)")
    ap.add_argument("--aux", type=float, default=0.0, help="weight of hidden-moment supervision (multi-weight models)")
    ap.add_argument("--ns", type=float, default=0.0, help="weight of the Navier--Stokes-tail penalty (collision networks)")
    ap.add_argument("--name", default=None, help="override model name in logs (e.g. RSH for untrained KLTC-phys)")
    args = ap.parse_args()

    sets = load_all(args.data)
    model = build(args.model, args.n)
    params = model.init(jax.random.PRNGKey(args.seed))
    name = (args.name or args.model) + (f"-aux{args.aux:g}" if args.aux > 0 else "") + (f"-ns{args.ns:g}" if args.ns > 0 else "")
    tag = f"{name.replace(':', '-')}_n{model.n}_s{args.seed}"
    os.makedirs(args.out, exist_ok=True)
    npar = n_params(params)
    log = dict(model=name, n=model.n, seed=args.seed, params=npar, history=[])

    t0 = time.time()
    if npar > 0 and args.epochs > 0:
        tr, va = to_j(sets["train"]), to_j(sets["val"])
        loss = make_loss(model, args.eta, args.aux, args.ns)
        val_loss_fn = make_loss(model, args.eta)          # model selection on chi/eps only
        sched = optax.cosine_decay_schedule(args.lr, args.epochs, alpha=0.02)
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
        state = opt.init(params)

        @jax.jit
        def step(params, state, b):
            l, g = jax.value_and_grad(loss)(params, b)
            ok = jnp.isfinite(l) & jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(g)]))
            g = jax.tree_util.tree_map(lambda x: jnp.where(ok, x, 0.0), g)
            upd, state2 = opt.update(g, state, params)
            params2 = optax.apply_updates(params, upd)
            return params2, state2, l

        val_loss = jax.jit(val_loss_fn)
        rng = np.random.default_rng(args.seed)
        ntr = tr["chi"].shape[0]
        best, best_params = float("inf"), params
        for ep in range(args.epochs):
            idx = rng.choice(ntr, args.batch, replace=False)
            b = {k: v[idx] for k, v in tr.items()}
            params, state, l = step(params, state, b)
            if ep % 50 == 0 or ep == args.epochs - 1:
                vl = float(val_loss(params, va))
                vl = vl if np.isfinite(vl) else float("inf")
                log["history"].append((ep, float(l), vl))
                if vl < best:
                    best, best_params = vl, params
                if ep % 500 == 0 or ep == args.epochs - 1:
                    print(f"[{tag}] ep {ep:5d} train {float(l):.3e} val {vl:.3e} ({time.time()-t0:.0f}s)", flush=True)
        params = best_params
        log["best_val"] = best
    log["train_time_s"] = time.time() - t0
    res, preds = evaluate(model, params, sets, args.eta)
    log["results"] = res
    with open(os.path.join(args.out, tag + ".json"), "w") as f:
        json.dump(log, f)
    np.savez_compressed(os.path.join(args.out, tag + "_pred.npz"),
                        **{f"{k}/{kk}": vv for k, v in preds.items() for kk, vv in v.items()})
    with open(os.path.join(args.out, tag + ".pkl"), "wb") as f:
        pickle.dump(jax.tree_util.tree_map(np.asarray, params), f)
    print(f"[{tag}] params={npar} " + " ".join(
        f"{k.split('_')[1]}: rmse={v['rmse_chi']:.4f} div={v['frac_diverged']:.2f}" for k, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
