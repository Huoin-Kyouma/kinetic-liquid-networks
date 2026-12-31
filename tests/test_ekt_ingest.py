"""End-to-end test of the external-data (full QCD EKT) ingestion path, using RTA
trajectories written to disk in the documented CSV/JSON format."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from lnnqgp.data import load_all
from lnnqgp.flows import bjorken, gubser
from lnnqgp.kinetic import Hierarchy

ROOT = os.path.join(os.path.dirname(__file__), "..")
SB16 = 16 * np.pi**2 / 30


def write(dirpath, name, t, eps, PL, meta):
    os.makedirs(dirpath, exist_ok=True)
    np.savetxt(os.path.join(dirpath, name + ".csv"), np.c_[t, eps, PL], delimiter=",",
               header="time,eps,PL", comments="")
    json.dump(meta, open(os.path.join(dirpath, name + ".json"), "w"))


@pytest.fixture(scope="module")
def external(tmp_path_factory):
    root = tmp_path_factory.mktemp("ekt")
    H = Hierarchy(32)
    ref = {}
    # Bjorken: long runs (for the eta/s calibration), physical units with 16 gluon dofs
    fl = bjorken(1.0, 400.0)
    s = np.linspace(fl.s0, fl.s1, 600)
    for i, (T0, xi) in enumerate([(2.0, 0.0), (3.0, 5.0), (4.0, 1.0)]):
        sol = H.solve(fl, 0.2, T0, xi, s)
        eps = SB16 * np.exp(sol["lneps"])
        PL = eps * (1 / 3 + 4 / 3 * sol["chi"])
        write(root / "train", f"b{i}", np.exp(s), eps, PL, {"geometry": "bjorken", "g0": sol["g"][1:7, 0].tolist()})     # raw g_l, as documented
        ref[("train", i)] = sol
    flg = gubser(-2.0, 2.0)
    sg = np.linspace(-2, 2, 400)
    for i, (T0, xi) in enumerate([(1.0, 3.0), (2.0, -0.5)]):
        sol = H.solve(flg, 0.2, T0, xi, sg)
        eps = SB16 * np.exp(sol["lneps"])
        PL = eps * (1 / 3 + 4 / 3 * sol["chi"])
        write(root / "test_gubser", f"g{i}", sg, eps, PL, {"geometry": "gubser"})
        ref[("test_gubser", i)] = sol
    sol = H.solve(flg, 0.2, 1.5, 2.0, sg)                  # a second training geometry, merged into train
    eps = SB16 * np.exp(sol["lneps"])
    write(root / "train_extra", "g_extra", sg, eps, eps * (1 / 3 + 4 / 3 * sol["chi"]), {"geometry": "gubser"})
    ref[("train", 3)] = sol
    ref["g0"] = [r["g"][1:7, 0] / 10 for k, r in sorted(ref.items(), key=str) if k[0] == "train" and k[1] < 3]
    out = root / "ingested.npz"
    subprocess.run([sys.executable, os.path.join(ROOT, "ekt", "ingest_ekt.py"), str(root), str(out)],
                   check=True, capture_output=True)
    return out, ref, s, sg


def test_ingested_observables_match(external):
    out, ref, s, sg = external
    S = load_all(str(out))
    for split in ("train", "test_gubser"):
        d = S[split]
        for i in range(d["chi"].shape[0]):
            sol = ref[(split, i)]
            grid = s if (split == "train" and i < 3) else sg
            chi = np.interp(d["s0"][i] + d["s"], grid, sol["chi"])
            le = np.interp(d["s0"][i] + d["s"], grid, sol["lneps"])
            assert np.max(np.abs(d["chi"][i] - chi)) < 1e-6
            assert np.max(np.abs(d["lneps"][i] - le)) < 1e-6        # Stefan-Boltzmann conversion
    assert S["test_gubser"]["asg"].min() < 0                          # Gubser rates attached
    assert list(S["train"]["geom"]) == [0, 0, 0, 1]                   # train_extra/ merged into train
    assert S["train"]["asg"][3].min() < 0 < S["train"]["asg"][0].min()


def test_initial_moments_convention(external):
    out, ref, *_ = external
    d = load_all(str(out))
    for i, g in enumerate(ref["g0"]):                                 # raw g_l in the JSON -> g_l/10 stored
        assert np.allclose(d["train"]["g0"][i], g, atol=1e-10)
    from lnnqgp.models import RS_TABLE
    g = d["test_gubser"]["g0"]                                         # not given: RS completion, not zeros
    for row in g:
        assert row[1] == pytest.approx(np.interp(row[0], RS_TABLE[:, 0], RS_TABLE[:, 1]))
        assert abs(row[1]) > 1e-4 or abs(row[0]) < 1e-3


def test_calibration_recovers_eta_over_s(external):
    out, *_ = external
    r = subprocess.run([sys.executable, os.path.join(ROOT, "ekt", "calibrate_eta.py"), str(out), "train", "20"],
                       check=True, capture_output=True, text=True)
    eta = float(r.stdout.split()[2])
    assert eta == pytest.approx(0.2, rel=0.03)
