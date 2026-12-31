"""Ingest trajectories from an external kinetic-theory code (e.g. full QCD EKT with
AMY 2<->2 + LPM-resummed 1<->2 kernels) into the benchmark's dataset format.

INPUT (one directory per split: train/ val/ test_bjorken/ test_gubser/ test_<anything>/; directories
       train_<anything>/ and val_<anything>/ are merged into train and val, so a split may mix geometries):
  <traj>.csv   columns (header required):
                 time         proper time tau (Bjorken), de Sitter time rho (Gubser), or t
                 eps          energy density (any units, consistently)
                 PL           pressure along the special (beam) axis
               optional:
                 theta,sigma  expansion and shear rate per unit `time` (required if geometry=custom)
  <traj>.json  {"geometry": "bjorken" | "gubser" | "custom",
                "g0": [g_2, g_4, ..., g_12] (optional: initial Legendre moments of the
                       energy-weighted angular distribution F(u), normalised g_0 = 1; raw g_l, NOT divided
                       by 10 - the conversion to the models' convention g_l/10 is done here. Missing
                       higher moments are taken from the Romatschke-Strickland state with the same chi),
                "eps_unit": optional factor so that eps/eps_unit = T^4 (Landau matching); default:
                       eps is converted with the Stefan-Boltzmann factor of `dof` gluon/quark dofs
                "dof": optional, default 16 (gluons)}

OUTPUT: an .npz in the same format as lnnqgp/data.py (uniform s-grid, ds = 0.04,
rates on the half-grid), directly usable by scripts/train.py. All trajectories of a split are resampled from
their own start s0 onto the same number of steps (the models only use the rates and ds, so geometries with
different time variables can share a split); per-trajectory s0 and geometry (0 bjorken, 1 gubser, 2 custom)
are stored, and 's' holds the step offsets s - s0.

usage:
  python ekt/ingest_ekt.py IN_DIR OUT.npz [--ds 0.04]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lnnqgp.flows import bjorken, gubser  # noqa: E402
from lnnqgp.models import RS_TABLE  # noqa: E402

SB = np.pi**2 / 30.0


GEOM = {"bjorken": 0, "gubser": 1, "custom": 2}


def load_traj(csv, meta):
    d = np.genfromtxt(csv, delimiter=",", names=True)
    t, eps, PL = d["time"], d["eps"], d["PL"]
    geom = meta.get("geometry", "bjorken")
    if "eps_unit" in meta:
        e = eps / meta["eps_unit"]
    else:
        e = eps / (SB * meta.get("dof", 16))          # -> T^4 for a Stefan-Boltzmann gas
    chi = 0.75 * (PL / eps - 1.0 / 3.0)
    if geom == "bjorken":
        s = np.log(t)
        flow = bjorken(t[0], t[-1])
        rates = lambda ss: flow.rates_s(ss)
    elif geom == "gubser":
        s = t
        flow = gubser(t[0], t[-1])
        rates = lambda ss: flow.rates_s(ss)
    elif geom == "custom":
        s = t
        th, sg = d["theta"], d["sigma"]
        rates = lambda ss: (np.ones_like(ss), np.interp(ss, s, th), np.interp(ss, s, sg))
    else:
        raise ValueError(geom)
    return s, np.log(e), chi, rates, meta.get("g0"), GEOM[geom]


def initial_moments(chi0, g0=None):
    """g_2/10 .. g_12/10 (the models' convention). Given raw moments g_l are divided by 10; missing ones are
    completed from the Romatschke-Strickland state with the same chi (never set to zero, which would be an
    isotropic higher-moment state inconsistent with chi0)."""
    rs = RS_TABLE
    out = np.array([np.interp(chi0, rs[:, 0], rs[:, k]) for k in range(6)])
    out[0] = chi0
    if g0 is not None:
        g = np.asarray(g0, dtype=float)[:6] / 10.0
        if abs(g[0] - chi0) > 1e-3:
            raise ValueError(f"g0[0]/10 = {g[0]:.4f} does not match chi0 = {chi0:.4f} from eps, PL: "
                             "g0 must hold raw Legendre moments g_l (normalised g_0 = 1), not g_l/10")
        out[:len(g)] = g
    return out


def resample(s, lne, chi, rates, g0, geom, s0, length, ds):
    n = int(np.floor(length / ds + 1e-9))
    grid = s0 + ds * np.arange(n + 1)
    half = s0 + 0.5 * ds * np.arange(2 * n + 1)
    a, ath, asg = rates(half)
    out = dict(chi=np.interp(grid, s, chi), lneps=np.interp(grid, s, lne), a=a, ath=ath, asg=asg,
               eta_s=np.nan, T0=np.exp(np.interp(s0, s, lne) / 4), xi0=np.nan, w0=np.nan,
               s0=s0, geom=geom)
    out["g0"] = initial_moments(out["chi"][0], g0)
    return grid - s0, out


def ingest(in_dir, out_path, ds=0.04):
    groups = {}
    for split in sorted(os.listdir(in_dir)):
        files = sorted(glob.glob(os.path.join(in_dir, split, "*.csv")))
        if not files:
            continue
        target = "train" if split.startswith("train") else "val" if split.startswith("val") else split
        groups.setdefault(target, []).extend(files)
    flat = {}
    for split, files in groups.items():
        trajs = []
        for f in files:
            meta = json.load(open(f[:-4] + ".json")) if os.path.exists(f[:-4] + ".json") else {}
            trajs.append(load_traj(f, meta))
        # every trajectory starts at its own s0; all are cut to the shortest duration in the split
        length = min(t[0][-1] - t[0][0] for t in trajs)
        items = []
        for s, lne, chi, rates, g0, geom in trajs:
            grid, it = resample(s, lne, chi, rates, g0, geom, s[0], length, ds)
            items.append(it)
        for k in items[0]:
            flat[f"{split}/{k}"] = np.stack([it[k] for it in items])
        flat[f"{split}/s"] = grid
        geoms = sorted({k for k, v in GEOM.items() if v in {it["geom"] for it in items}})
        print(f"{split}: {len(items)} trajectories ({', '.join(geoms)}), duration {grid[-1]:.3f} in s")
    np.savez_compressed(out_path, **flat)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out")
    ap.add_argument("--ds", type=float, default=0.04)
    a = ap.parse_args()
    ingest(a.in_dir, a.out, a.ds)
