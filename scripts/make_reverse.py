"""Reverse-transfer datasets: train and validate on Gubser flow, test on Bjorken flow, random flows and
held-out Gubser flow. Test sets are copied unchanged from the forward datasets, so forward and reverse
errors on a given test set are directly comparable.

Writes results/dataset_rev.npz (setting a), dataset_coupled_rev.npz (setting e), dataset_llqcd_rev.npz (f)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from multiprocessing import Pool
import numpy as np
from lnnqgp.kinetic import Hierarchy
from lnnqgp.data import make_gubser, ETA_S
from lnnqgp.data_llqcd import _jobs, _run

TESTS = ("test_bjorken", "test_gubser", "test_synthetic")


def write(src, dst, train, val):
    z = np.load(src)
    out = {f"test_{k[5:]}": None for k in ()}
    out = {k: z[k] for k in z.files if k.split("/")[0] in TESTS}
    for name, d in (("train", train), ("val", val)):
        for k, v in d.items():
            out[f"{name}/{k}"] = v
    np.savez_compressed(dst, **out)
    print(dst, {k: out[k].shape for k in out if k.endswith("/chi")}, flush=True)


def hierarchy_sets(src, dst, kernel, seed):
    rng = np.random.default_rng(seed)
    hier = Hierarchy(32, kernel)
    train = make_gubser(256, rng, hier, ETA_S)
    val = make_gubser(64, rng, hier, ETA_S)
    keys = [k.split("/")[1] for k in np.load(src).files if k.startswith("test_gubser/")]
    train = {k: v for k, v in train.items() if k in keys}
    val = {k: v for k, v in val.items() if k in keys}
    write(src, dst, train, val)


def llqcd_sets(seed=31, n_train=192, n_val=48):
    rng = np.random.default_rng(seed)
    sets = {}
    with Pool(2) as pool:
        for name, n in (("train", n_train), ("val", n_val)):
            res = [r for r in pool.map(_run, _jobs("gubser", n, rng)) if r is not None]
            items, s = [r[0] for r in res], res[0][1]
            sets[name] = {k: np.stack([it[k] for it in items]) for k in items[0]}
            sets[name]["s"] = s
    write("results/dataset_llqcd.npz", "results/dataset_llqcd_rev.npz", sets["train"], sets["val"])


if __name__ == "__main__":
    # settings (a) and (e); setting (f) is built by scripts/build_llqcd_all.sh (or: make_reverse.py llqcd)
    if "llqcd" in sys.argv[1:]:
        llqcd_sets()
    else:
        hierarchy_sets("results/dataset.npz", "results/dataset_rev.npz", "rta", 21)
        hierarchy_sets("results/dataset_coupled.npz", "results/dataset_coupled_rev.npz", "coupled", 22)
