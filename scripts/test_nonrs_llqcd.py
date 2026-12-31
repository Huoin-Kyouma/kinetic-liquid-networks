"""Zero-shot non-RS & non-thermal-occupancy stress test for leading-log QCD (setting f).

Generates 32 Bjorken + 32 Gubser trajectories from initial gluon distributions outside the
Romatschke-Strickland Bose-Einstein family:
  - half: bimodal or ring angular distributions (as in setting d) with non-thermal amplitude A in [0.4, 2.5]
  - half: over-/under-occupied Bose-Einstein spectra f(q, u) = A / (exp(q sqrt(1 + xi u^2)) - 1)
          with fugacity-like occupancy factor A in [0.3, 2.5] (so initial particle number r_2 != 0!)
Evaluates all Bjorken-RS-trained models from results/runs_llqcd/ without retraining.
Writes results/dataset_llqcd_nonrs.npz and results/llqcd_nonrs_eval.json.
"""
import glob, json, os, pickle, re, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from lnnqgp.data import _grid, sample_xi
from lnnqgp.data_llqcd import ETA_S_LL, make_solver
from lnnqgp.flows import bjorken, gubser
from lnnqgp.kinetic import sample_nonrs

_L = None
def _solver():
    global _L
    if _L is None:
        _L = make_solver()
    return _L


def _make_ic(L, rng, T0):
    if rng.random() < 0.5:
        # Bimodal / ring angular distribution (non-RS g_4, g_6) + non-thermal amplitude scaling
        Ffun, _ = sample_nonrs(rng)
        Au = np.maximum(Ffun(L.u), 1e-6)
        Au = Au / (0.5 * np.sum(L.wu * Au))   # normalise angular average to 1 before scaling
        amp = float(np.exp(rng.uniform(np.log(0.5), np.log(1.8))))
        f = (amp * Au[None, :]) / np.expm1(L.q)[:, None]
    else:
        # Over- or under-occupied RS-like spectrum (chemical imbalance r_2 != 0; moderate xi for fast BDF)
        xi0 = float(np.exp(rng.uniform(np.log(0.4), np.log(12.0))) - 1.0)
        amp = float(np.exp(rng.uniform(np.log(0.4), np.log(1.8))))
        r = np.sqrt(1.0 + xi0 * L.u**2)
        f = amp / np.expm1(L.q[:, None] * r[None, :])
    eps, *_ = L.moments(f, 1.0)
    lnS0 = 0.25 * np.log(T0**4 / eps)     # rescale comoving momentum so eps = T0^4 while keeping occupancy amp!
    return f, lnS0


def _run_job(job):
    kind, T0, seed = job
    rng = np.random.default_rng(seed)
    L = _solver()
    flow = bjorken(1.0, np.e**4) if kind == "bjorken" else gubser(-2.0, 2.0)
    s, half = _grid(flow.s0, flow.s1)
    f0, lnS0 = _make_ic(L, rng, T0)
    try:
        sol = L.solve(flow, None, None, s, mw=True, f0=f0, lnS0=lnS0)
    except Exception:
        return None
    if not np.all(np.isfinite(sol["chi"])) or sol["chi"].min() < -0.25 or sol["chi"].max() > 0.5:
        return None
    a, ath, asg = flow.rates_s(half)
    return dict(chi=sol["chi"], lneps=sol["lneps"], a=a, ath=ath, asg=asg, eta_s=ETA_S_LL,
                T0=T0, xi0=np.nan, g0=sol["g"][1:7, 0] / 10.0, w0=T0 / (5 * ETA_S_LL),
                mw0=sol["mw"][0]), s


def build_dataset(path="results/dataset_llqcd_nonrs.npz", n_each=24, procs=6):
    if os.path.exists(path):
        print(f"Using existing {path}", flush=True)
        return
    rng = np.random.default_rng(777)
    flat = {}
    with Pool(procs) as pool:
        for name, kind in (("test_bjorken", "bjorken"), ("test_gubser", "gubser")):
            jobs = []
            for _ in range(int(n_each * 1.3)):
                if kind == "bjorken":
                    T0 = float(np.exp(rng.uniform(np.log(0.05), np.log(2.0)))) * 5 * ETA_S_LL
                else:
                    T0 = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
                jobs.append((kind, T0, int(rng.integers(1 << 30))))
            res = []
            for r in pool.imap_unordered(_run_job, jobs):
                if r is not None:
                    res.append(r)
                    if len(res) % 6 == 0 or len(res) == n_each:
                        print(f"  {name}: {len(res)}/{n_each}", flush=True)
                    if len(res) >= n_each:
                        break
            items, s = [r[0] for r in res], res[0][1]
            for k in items[0]:
                flat[f"{name}/{k}"] = np.stack([it[k] for it in items])
            flat[f"{name}/s"] = s
            print(f"Built {name}: {len(items)} trajectories, r_2 range=[{flat[f'{name}/mw0'][:,0,0].min():.2f}, {flat[f'{name}/mw0'][:,0,0].max():.2f}]", flush=True)
    np.savez_compressed(path, **flat)


def eval_models(data_path="results/dataset_llqcd_nonrs.npz", rundir="results/runs_llqcd"):
    import jax
    import jax.numpy as jnp
    from lnnqgp.data import load_all
    from lnnqgp.models import build, simulate

    sets = load_all(data_path)
    KEYS = ("chi", "lneps", "a", "ath", "asg", "g0", "mw0")
    to_j = lambda d: {k: jnp.asarray(d[k], dtype=jnp.float32) for k in KEYS if k in d}

    tags = [
        "DNMR_n1", "TOH_n1", "aHydro_n1", "RSH_n3", "MLC_n3",
        "GRU_n32", "GRU-rate_n32", "GRU-K_n32", "NODE-affine_n3", "NODE-affine_n8",
        "KLTC-C-lin_n5", "KLTC-C-sym_n5", "KLTC-C-sym-fixc_n5", "KLTC-C-sym-fixcW_n5",
        "KLTC-MW-w2345-a3_n15", "KLTC-MWGPK-w2345-a3_n15", "KLTC-MWGPCK-w2345-a3_n15",
        "KLTC-MWGPMK-w2345-a3_n15", "KLTC-MWGPM-w2345-a3_n15",
    ]
    out = {}
    for tag in tags:
        fs = sorted(glob.glob(f"{rundir}/{tag}_s*.json"))
        if not fs:
            continue
        vals = {"test_bjorken": [], "test_gubser": []}
        divs = {"test_bjorken": [], "test_gubser": []}
        for f in fs:
            meta = json.load(open(f))
            name = re.sub(r"-ns[0-9.]+$", "", meta["model"])
            m = build("KLTC-phys-lin-fixcW" if name == "RSH" else name, meta["n"])
            pk = f[:-5] + ".pkl"
            params = jax.tree_util.tree_map(jnp.asarray, pickle.load(open(pk, "rb"))) if os.path.exists(pk) else m.init(jax.random.PRNGKey(0))
            for sp in ("test_bjorken", "test_gubser"):
                b = to_j(sets[sp])
                cp, lp = map(np.asarray, simulate(m, params, b, ETA_S_LL))
                chi = np.asarray(b["chi"])
                bad = ~np.isfinite(cp).all(1) | ~np.isfinite(lp).all(1) | (np.abs(np.nan_to_num(cp, nan=9)) > 2).any(1)
                good = ~bad
                rmse = float(np.sqrt(np.mean((cp[good] - chi[good]) ** 2))) * 1e3 if good.any() else float("nan")
                vals[sp].append(rmse)
                divs[sp].append(float(bad.mean()))
        out[tag] = {sp: dict(mean=float(np.nanmean(vals[sp])), std=float(np.nanstd(vals[sp])),
                             div=float(np.mean(divs[sp])), seeds=len(fs)) for sp in vals}
        print(f"  {tag:28s}: Bjorken_nonRS={out[tag]['test_bjorken']['mean']:6.2f}({out[tag]['test_bjorken']['std']:.2f}) "
              f"Gubser_nonRS={out[tag]['test_gubser']['mean']:6.2f}({out[tag]['test_gubser']['std']:.2f})", flush=True)
    json.dump(out, open("results/llqcd_nonrs_eval.json", "w"), indent=1)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args()
    if not args.eval_only:
        build_dataset(procs=args.procs)
    if not args.build_only:
        eval_models()
