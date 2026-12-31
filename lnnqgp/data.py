"""Dataset generation from the kinetic-theory ground truth.

Every trajectory is stored on a uniform s-grid with step ds, plus the flow rates
on the half-step grid (needed by RK4 / fixed-step integrators).
"""
from __future__ import annotations

import numpy as np

from .flows import Flow, bjorken, gubser, synthetic
from .kinetic import Hierarchy, eta_over_s, sample_nonrs

ETA_S = 0.2   # conformal: only the combination T * tau / (eta/s) matters
DS = 0.04


def _pack(flow: Flow, s_grid, half, sol, eta_s, T0, xi0):
    a, ath, asg = flow.rates_s(half)
    return dict(chi=sol["chi"], lneps=sol["lneps"], a=a, ath=ath, asg=asg,
                eta_s=eta_s, T0=T0, xi0=xi0 if np.isscalar(xi0) else np.nan,
                g0=sol["g"][1:7, 0] / 10.0)          # initial moments g_2..g_12 (/10)


def _ic(rng, ic, xi_range):
    """Initial state: RS anisotropy (float) or a non-RS angular distribution (callable)."""
    if ic == "rs":
        return sample_xi(rng, *xi_range)
    if ic == "nonrs":
        return sample_nonrs(rng)[0]
    if ic == "mixed":
        return sample_xi(rng, *xi_range) if rng.random() < 0.5 else sample_nonrs(rng)[0]
    raise ValueError(ic)


def _grid(s0, s1, ds=DS):
    n = int(round((s1 - s0) / ds))
    s = s0 + ds * np.arange(n + 1)
    half = s0 + 0.5 * ds * np.arange(2 * n + 1)
    return s, half


def _collect(items, s):
    out = {k: np.stack([it[k] for it in items]) for k in items[0]}
    out["s"] = s
    return out


def sample_xi(rng, lo=-0.8, hi=30.0):
    return float(np.exp(rng.uniform(np.log(1 + lo), np.log(1 + hi))) - 1)


def make_bjorken(n, rng, hier=None, eta=ETA_S, ic='rs', w0_range=(0.05, 2.0), xi_range=(-0.8, 30.0), tau1=np.e**4):
    """Bjorken flow from tau0=1 to tau1. w0 = tau0/tau_R(tau0) sets the initial Knudsen number."""
    hier = hier or Hierarchy(32)
    flow = bjorken(1.0, tau1)
    s, half = _grid(flow.s0, flow.s1)
    items = []
    for _ in range(n):
        w0 = float(np.exp(rng.uniform(*np.log(w0_range))))
        # NB: T0 is set with the reference ETA_S, so for a temperature-dependent eta/s (setting c) the
        # *actual* inverse Knudsen number T0/(5 eta/s(T0)) (stored as 'w0') spans ~0.007-2.1, not w0_range.
        T0 = w0 * 5 * ETA_S / 1.0
        xi0 = _ic(rng, ic, xi_range)
        sol = hier.solve(flow, eta, T0, xi0, s)
        it = _pack(flow, s, half, sol, eta_over_s(T0, eta), T0, xi0)
        it["w0"] = T0 / (5 * eta_over_s(T0, eta))
        items.append(it)
    return _collect(items, s)


def make_gubser(n, rng, hier=None, eta=ETA_S, ic='rs', T0_range=(0.3, 3.0), xi_range=(-0.8, 30.0), rho0=-2.0, rho1=2.0):
    hier = hier or Hierarchy(32)
    flow = gubser(rho0, rho1)
    s, half = _grid(flow.s0, flow.s1)
    items = []
    for _ in range(n):
        T0 = float(np.exp(rng.uniform(*np.log(T0_range))))
        xi0 = _ic(rng, ic, xi_range)
        sol = hier.solve(flow, eta, T0, xi0, s)
        it = _pack(flow, s, half, sol, eta_over_s(T0, eta), T0, xi0)
        it["w0"] = T0 / (5 * eta_over_s(T0, eta))
        items.append(it)
    return _collect(items, s)


def make_synthetic(n, rng, hier=None, eta=ETA_S, ic='rs', T0_range=(0.3, 3.0), xi_range=(-0.8, 30.0), s1=4.0):
    hier = hier or Hierarchy(32)
    items = []
    s = half = None
    while len(items) < n:
        flow = synthetic(rng, s1=s1)
        s, half = _grid(flow.s0, flow.s1)
        T0 = float(np.exp(rng.uniform(*np.log(T0_range))))
        xi0 = _ic(rng, ic, xi_range)
        try:
            sol = hier.solve(flow, eta, T0, xi0, s)
        except RuntimeError:
            continue
        # keep the test inside the physical/numerical range of the ground truth
        if not np.all(np.isfinite(sol["chi"])) or sol["chi"].min() < -0.25 or sol["chi"].max() > 0.5:
            continue
        it = _pack(flow, s, half, sol, eta_over_s(T0, eta), T0, xi0)
        it["w0"] = T0 / (5 * eta_over_s(T0, eta))
        items.append(it)
    return _collect(items, s)


def build_all(path, seed=0, n_train=256, n_val=64, n_test=128, kernel="rta", eta=ETA_S,
              ic_train="rs", ic_test="rs"):
    rng = np.random.default_rng(seed)
    hier = Hierarchy(32, kernel)
    sets = dict(
        train=make_bjorken(n_train, rng, hier, eta, ic=ic_train),
        val=make_bjorken(n_val, rng, hier, eta, ic=ic_train),
        test_bjorken=make_bjorken(n_test, rng, hier, eta, ic=ic_test),
        test_gubser=make_gubser(n_test, rng, hier, eta, ic=ic_test),
        test_synthetic=make_synthetic(n_test, rng, hier, eta, ic=ic_test),
    )
    flat = {f"{k}/{kk}": vv for k, v in sets.items() for kk, vv in v.items()}
    np.savez_compressed(path, **flat)
    return sets


def load_all(path):
    z = np.load(path)
    sets = {}
    for key in z.files:
        k, kk = key.split("/")
        sets.setdefault(k, {})[kk] = z[key]
    return sets
