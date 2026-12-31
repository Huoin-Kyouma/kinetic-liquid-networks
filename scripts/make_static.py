"""Static-relaxation trajectories of leading-log QCD (sigma = theta = 0) and the augmented datasets.

Each trajectory starts from a finite-amplitude anisotropic distribution in a static box at T = 1 and
relaxes under collisions alone. Two shape families are used so that both the angular and the
*momentum* structure of the anisotropy vary:
  'stretch' : f = f_BE(q (1 + A P_2(u)))          (linearises to the Kubo shear source -A P_2 q f(1+f))
  'rs'      : f = f_BE(q sqrt(1 + xi u^2)) / norm  (Romatschke--Strickland)
Time spans t1 = 4 a with a in [1, 3] (t1/tau_R ~ 4-12), on the common s-grid s in [0, 4].

Writes results/dataset_llqcd_static.npz          (Bjorken + static for train/val)
       results/dataset_llqcd_multigeom_static.npz (Bjorken + random flows + static)
and a held-out 'test_static' split in both."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from multiprocessing import Pool
import numpy as np
from numpy.polynomial import legendre as L
from lnnqgp.flows import Flow
from lnnqgp.data import _grid
from lnnqgp.data_llqcd import XI_COLL, ETA_S_LL, make_solver
from lnnqgp.llqcd import LLQCD

_L = None


def solver():
    global _L
    if _L is None:
        _L = make_solver()
    return _L


def static(a):
    return Flow("static", 0.0, 4.0, a=lambda s: a * np.ones_like(np.asarray(s, float)),
                theta=lambda s: np.zeros_like(np.asarray(s, float)),
                sigma=lambda s: np.zeros_like(np.asarray(s, float)))


def initial(kind, amp):
    Lq = solver()
    q, u = Lq.q[:, None], Lq.u[None, :]
    if kind == "stretch":
        P2 = 0.5 * (3 * u**2 - 1)
        f = 1.0 / np.expm1(q * (1 + amp * P2))
    else:
        f = 1.0 / np.expm1(q * np.sqrt(1 + amp * u**2))
    eps, *_ = Lq.moments(f, 1.0)
    fbe = 1.0 / np.expm1(q) * np.ones_like(u)
    eps0, *_ = Lq.moments(fbe, 1.0)
    lnS0 = 0.25 * np.log(eps0 / eps)          # rescale momenta so that T_eff = 1
    return f, lnS0


def run(job):
    kind, amp, a = job
    flow = static(a)
    s, half = _grid(flow.s0, flow.s1)
    f0, lnS0 = initial(kind, amp)
    try:
        sol = solver().solve(flow, None, None, s, mw=True, f0=f0, lnS0=lnS0)
    except Exception as e:
        print("fail", job, e, flush=True)
        return None
    if not np.all(np.isfinite(sol["chi"])):
        return None
    aa, ath, asg = flow.rates_s(half)
    T0 = float(np.exp(sol["lneps"][0] / 4))
    return dict(chi=sol["chi"], lneps=sol["lneps"], a=aa, ath=ath, asg=asg, eta_s=ETA_S_LL, T0=T0,
                xi0=amp, g0=sol["g"][1:7, 0] / 10.0, w0=T0 / (5 * ETA_S_LL), mw0=sol["mw"][0], mw=sol["mw"])


def jobs(n, rng):
    out = []
    for i in range(n):
        if i % 2 == 0:
            out.append(("stretch", float(rng.uniform(-0.6, 0.8)), float(rng.uniform(1, 3))))
        else:
            out.append(("rs", float(np.exp(rng.uniform(np.log(0.3), np.log(30))) - 0.9 * rng.integers(2)),
                        float(rng.uniform(1, 3))))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    sizes = dict(train=64, val=16, test_static=48)
    stat = {}
    with Pool(2) as pool:
        for name, n in sizes.items():
            res = [r for r in pool.map(run, jobs(n, rng)) if r is not None]
            stat[name] = {k: np.stack([r[k] for r in res]) for k in res[0]}
            print(name, len(res), flush=True)
    for src, dst in (("dataset_llqcd", "dataset_llqcd_static"),
                     ("dataset_llqcd_multigeom", "dataset_llqcd_multigeom_static")):
        z = dict(np.load(f"results/{src}.npz"))
        for name in ("train", "val"):
            keys = [k.split("/")[1] for k in z if k.startswith(name + "/") and k != f"{name}/s"]
            keys = [k for k in keys if k in stat[name]]
            for k in [k.split("/")[1] for k in list(z) if k.startswith(name + "/")]:
                if k != "s" and k not in keys:
                    del z[f"{name}/{k}"]           # drop series not available for static runs (e.g. mw)
            for k in keys:
                z[f"{name}/{k}"] = np.concatenate([z[f"{name}/{k}"], stat[name][k]])
        for k, v in stat["test_static"].items():
            z[f"test_static/{k}"] = v
        z["test_static/s"] = z["train/s"]
        np.savez_compressed(f"results/{dst}.npz", **z)
        print(dst, {k: z[k].shape for k in z if k.endswith("/chi")}, flush=True)
