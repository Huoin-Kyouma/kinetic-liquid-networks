"""Fast follow-up to Part 5a (Major #3):
Lock ONLY the IR-regular l=2 shear collision block K_2(0) = K_2^Gal(k=3,4,5) (lambda_max = 8.5,
non-stiff under RK4!) while training K_0, K_4, K_6, and SO(3)-invariant chemistry modulation D_l(r).
This guarantees EXACT equilibrium eta/s = 0.200, tau_pi T/(eta/s) = 6.327, and gamma_0 = 1.90
by construction while learning far-from-equilibrium nonlinear corrections!"""
import json, os, sys, time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import optax

from lnnqgp.data import load_all
from lnnqgp.data_llqcd import ETA_S_LL, make_solver
from lnnqgp.models import build
from npb_audit_part5a_ir_galerkin_and_nonlinear import galerkin_blocks_for_weights
from npb_audit_part5c_timestep_and_tails import simulate_substep

os.chdir(os.path.join(os.path.dirname(__file__), ".."))
t0 = time.time()

Lq_c1 = make_solver(40, 16, 30.0, chem=1.0)
Lq_c0 = make_solver(40, 16, 30.0, chem=0.0)
gal345_c1, _, _ = galerkin_blocks_for_weights(Lq_c1, (3, 4, 5), use_continuum_gram=True)
gal345_c0, _, _ = galerkin_blocks_for_weights(Lq_c0, (3, 4, 5), use_continuum_gram=True)

ds_llqcd = load_all("results/dataset_llqcd.npz")
z_el = np.load("results/dataset_llqcd_elastic.npz", allow_pickle=False)
ds_el = {sp: {k.split("/")[1]: z_el[k] for k in z_el.files if k.startswith(f"{sp}/")}
         for sp in ("train", "val", "test_bjorken", "test_gubser", "test_synthetic")}

m_ir = build("KLTC-MWGPMK:w345:a3", 11)
res = {}
for ds_name, sets, g_blocks in [("llqcd", ds_llqcd, gal345_c1), ("elastic", ds_el, gal345_c0)]:
    tr = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in sets["train"].items()}
    va = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in sets["val"].items()}
    bj_l, gb_l, rn_l, eta_l, rat_l, g0_l = [], [], [], [], [], []
    for s_idx in range(3):
        p0 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), m_ir.init(jax.random.PRNGKey(s_idx)))
        fixed = {"L2": jnp.asarray(g_blocks[2]["L"], dtype=jnp.float64)}
        trainable = {k: v for k, v in p0.items() if k != "L2"}

        def loss_fn(tp, b):
            cp, lp = simulate_substep(m_ir, {**fixed, **tp}, b, ETA_S_LL, substeps=8)
            return jnp.mean((cp - b["chi"])**2) / 0.01 + jnp.mean((lp - b["lneps"])**2) * 0.1

        epochs = 1500
        sched = optax.cosine_decay_schedule(3e-3, epochs, alpha=0.02)
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
        st = opt.init(trainable)

        @jax.jit
        def step(tp, state, b):
            l, g = jax.value_and_grad(loss_fn)(tp, b)
            ok = jnp.isfinite(l) & jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(g)]))
            g = jax.tree_util.tree_map(lambda x: jnp.where(ok, x, 0.0), g)
            upd, st2 = opt.update(g, state, tp)
            return optax.apply_updates(tp, upd), st2

        val_fn = jax.jit(loss_fn)
        rng = np.random.default_rng(s_idx)
        ntr = tr["chi"].shape[0]
        bs = min(32, ntr)
        best, best_tp = float("inf"), trainable
        for ep in range(epochs):
            idx = rng.choice(ntr, bs, replace=False)
            trainable, st = step(trainable, st, {k: v[idx] for k, v in tr.items()})
            if ep % 50 == 0 or ep == epochs - 1:
                vl = float(val_fn(trainable, va))
                if np.isfinite(vl) and vl < best:
                    best, best_tp = vl, trainable
        full_p = {**fixed, **best_tp}
        evs = {}
        for sp in ("test_bjorken", "test_gubser", "test_synthetic"):
            b = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in sets[sp].items()}
            cp, _ = simulate_substep(m_ir, full_p, b, ETA_S_LL, substeps=8)
            evs[sp] = float(np.sqrt(np.mean((np.asarray(cp) - np.asarray(b["chi"]))**2)))
        bj_l.append(evs["test_bjorken"]); gb_l.append(evs["test_gubser"]); rn_l.append(evs["test_synthetic"])
        K_eq = np.asarray(m_ir.kmat(full_p), dtype=jnp.float64)
        c_eq = np.asarray(m_ir.source(full_p), dtype=jnp.float64)
        l2_ix = [t[0] for t in m_ir.tmap if t[2] == 1]
        K2 = K_eq[np.ix_(l2_ix, l2_ix)]; c2 = c_eq[l2_ix]
        e0 = np.zeros(len(l2_ix)); e0[0] = 1.0
        v1 = np.linalg.solve(K2, c2); v2 = np.linalg.solve(K2, v1)
        I0 = float(e0 @ v1); I1 = float(e0 @ v2)
        eta_l.append(float(-2.5 * ETA_S_LL * I0))
        rat_l.append(float(-2.0 * I1 / (I0**2)))
        g0_l.append(float((K2 @ c2)[0] / c2[0]))

    res[f"{ds_name}|MWGPMK-K2Lock(k=345)"] = dict(
        bj=[float(np.mean(bj_l)), float(np.std(bj_l))],
        gub=[float(np.mean(gb_l)), float(np.std(gb_l))],
        rnd=[float(np.mean(rn_l)), float(np.std(rn_l))],
        eta_s=[float(np.mean(eta_l)), float(np.std(eta_l))],
        ratio=[float(np.mean(rat_l)), float(np.std(rat_l))],
        gamma0=[float(np.mean(g0_l)), float(np.std(g0_l))],
    )
    r = res[f"{ds_name}|MWGPMK-K2Lock(k=345)"]
    print(
        f"  [{ds_name:7s} | MWGPMK-K2Lock(k=345)] Bj={r['bj'][0]*1e3:5.2f}({r['bj'][1]*1e3:.2f}) "
        f"Gub={r['gub'][0]*1e3:5.2f}({r['gub'][1]*1e3:.2f}) Rnd={r['rnd'][0]*1e3:5.2f}({r['rnd'][1]*1e3:.2f}) | "
        f"eta={r['eta_s'][0]:.4f} rat={r['ratio'][0]:.3f} g0={r['gamma0'][0]:.3f} [{time.time()-t0:.1f}s]",
        flush=True,
    )

with open("results/npb_audit_part5a_k2lock.json", "w") as f:
    json.dump(res, f, indent=1)
print("Saved results/npb_audit_part5a_k2lock.json")
