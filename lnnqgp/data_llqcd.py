"""Datasets from leading-log QCD (Yang-Mills) kinetic theory, same protocol and format as data.py."""
from __future__ import annotations

import os

import numpy as np
from multiprocessing import Pool

from .data import _grid, sample_xi
from .flows import bjorken, gubser, synthetic
from .llqcd import LLQCD

XI_COLL = 15.0
ETA_S_LL = 0.198        # scripts/calibrate_llqcd.py (Navier-Stokes tail, with CHEM): 0.1984 +- 0.0001; Kubo: 0.199
# number-changing (inelastic) relaxation: tau_chem = CHEM * tau_R (0 = elastic only). The environment variable
# LNNQGP_CHEM overrides it for the sensitivity study (scripts/chem_sensitivity.sh).
CHEM = float(os.environ.get("LNNQGP_CHEM", 1.0))


def make_solver(nq=40, nu=16, qmax=30.0, chem=None):
    """The leading-log QCD solver used for every data set, calibration and linear-response calculation."""
    return LLQCD(nq=nq, nu=nu, qmax=qmax, xi=XI_COLL, chem=CHEM if chem is None else chem, eta_ref=ETA_S_LL)

_L = None


def _solver():
    global _L
    if _L is None:
        _L = make_solver()
    return _L


def _run(job, mw=False):
    kind, T0, xi0, seed = job
    if kind == "bjorken":
        flow = bjorken(1.0, np.e**4)
    elif kind == "gubser":
        flow = gubser(-2.0, 2.0)
    else:
        flow = synthetic(np.random.default_rng(seed), s1=4.0)
    s, half = _grid(flow.s0, flow.s1)
    try:
        sol = _solver().solve(flow, T0, xi0, s, mw=mw)
    except Exception:
        return None
    if not np.all(np.isfinite(sol["chi"])) or sol["chi"].min() < -0.25 or sol["chi"].max() > 0.5:
        return None
    a, ath, asg = flow.rates_s(half)
    out = dict(chi=sol["chi"], lneps=sol["lneps"], a=a, ath=ath, asg=asg, eta_s=ETA_S_LL, T0=T0,
               xi0=xi0, g0=sol["g"][1:7, 0] / 10.0, w0=T0 / (5 * ETA_S_LL))
    if mw:
        out["mw"] = sol["mw"]                    # (N_t, 4, 4): [r_k, g2/10, g4/10, g6/10], k = 2..5
        out["mw0"] = sol["mw"][0]
    return out, s


def _run_mw(job):
    return _run(job, mw=True)


def _jobs(kind, n, rng):
    out = []
    for _ in range(n):
        if kind == "bjorken":
            T0 = float(np.exp(rng.uniform(np.log(0.05), np.log(2.0)))) * 5 * ETA_S_LL
        else:
            T0 = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
        out.append((kind, T0, sample_xi(rng), int(rng.integers(1 << 30))))
    return out


def build_llqcd(path, seed=3, n_train=192, n_val=48, n_test=96, procs=2):
    """All splits of setting (f); the same seed and jobs as the original data set, new collision physics."""
    rng = np.random.default_rng(seed)
    spec = dict(train=("bjorken", n_train), val=("bjorken", n_val), test_bjorken=("bjorken", n_test),
                test_gubser=("gubser", n_test), test_synthetic=("synthetic", int(n_test * 1.3)))
    flat = {}
    with Pool(procs) as pool:
        for name, (kind, n) in spec.items():
            # multi-weight moments are recorded in the same pass: initial values (mw0) for every split,
            # full time series (mw, used only for optional hidden-moment supervision) for train/val
            res = [r for r in pool.map(_run_mw, _jobs(kind, n, rng)) if r is not None]
            if name == "test_synthetic":
                res = res[:n_test]
            items, s = [r[0] for r in res], res[0][1]
            if name not in ("train", "val"):
                for it in items:
                    it.pop("mw")
            for k in items[0]:
                flat[f"{name}/{k}"] = np.stack([it[k] for it in items])
            flat[f"{name}/s"] = s
            print(name, len(items), flush=True)
    np.savez_compressed(path, **flat)


def add_moment_series(path, seed=3, n_train=192, n_val=48, procs=2):
    """Regenerate train/val with multi-weight moment time series (same jobs/seed as build_llqcd)."""
    rng = np.random.default_rng(seed)
    z = dict(np.load(path))
    with Pool(procs) as pool:
        for name, n in (("train", n_train), ("val", n_val)):
            res = [r for r in pool.map(_run_mw, _jobs("bjorken", n, rng)) if r is not None]
            items = [r[0] for r in res]
            chi = np.stack([it["chi"] for it in items])
            assert chi.shape == z[f"{name}/chi"].shape and np.max(np.abs(chi - z[f"{name}/chi"])) < 1e-6, name
            z[f"{name}/mw"] = np.stack([it["mw"] for it in items])
            print(name, z[f"{name}/mw"].shape, flush=True)
    np.savez_compressed(path, **z)
