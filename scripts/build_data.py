"""Build the three ground-truth datasets (same random seed -> same flows/ICs)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lnnqgp.data import build_all
from lnnqgp.kinetic import eta_s_T
which = sys.argv[1:] or ["rta", "diff", "etaT"]
if "rta" in which:  build_all("results/dataset.npz", kernel="rta")
if "diff" in which: build_all("results/dataset_diff.npz", kernel="diff")
if "etaT" in which: build_all("results/dataset_etaT.npz", kernel="rta", eta=eta_s_T)
if "nonrs" in which:   # train on mixed RS/non-RS Bjorken, test on non-RS initial states only
    build_all("results/dataset_nonrs.npz", kernel="rta", ic_train="mixed", ic_test="nonrs", seed=1)
if "coupled" in which:  # non-diagonal, nonlinear collision kernel
    build_all("results/dataset_coupled.npz", kernel="coupled", seed=2)
if "llqcd" in which:    # leading-log QCD (Yang-Mills) kinetic theory
    from lnnqgp.data_llqcd import build_llqcd
    build_llqcd("results/dataset_llqcd.npz")
