"""Evaluate already-trained models on another dataset's test sets (no retraining).

usage: python scripts/eval_transfer.py RUNDIR DATASET OUTDIR [models...]
e.g.   python scripts/eval_transfer.py results/runs results/dataset_nonrs.npz results/runs_nonrs_fromRS
"""
import glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lnnqgp.data import load_all
from lnnqgp.models import build
from scripts.train import evaluate

rundir, data, out = sys.argv[1:4]
models = sys.argv[4:] or ["DNMR", "aHydro", "RSH", "KLTC-phys", "KLTC", "GRU", "NODE-K"]
os.makedirs(out, exist_ok=True)
sets = load_all(data)
for f in sorted(glob.glob(f"{rundir}/*.json")):
    d = json.load(open(f))
    if d["model"] not in models and os.path.basename(f)[:-5].rsplit("_s", 1)[0] not in models:
        continue
    base = "KLTC-phys" if d["model"] == "RSH" else d["model"]
    m = build(base, d["n"])
    pk = f[:-5] + ".pkl"
    params = pickle.load(open(pk, "rb")) if os.path.exists(pk) else {}
    res, _ = evaluate(m, params, sets, os.environ.get("ETA", "const"))
    d2 = dict(model=d["model"], n=d["n"], seed=d["seed"], params=d["params"], results=res, trained_on=rundir)
    json.dump(d2, open(os.path.join(out, os.path.basename(f)), "w"))
    print(d["model"], d["n"], d["seed"], " ".join(f"{k.split('_')[1]}={v['rmse_chi']:.4f}" for k, v in res.items()), flush=True)
