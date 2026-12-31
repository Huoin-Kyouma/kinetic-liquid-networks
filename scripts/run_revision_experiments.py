"""Run all targeted revision experiments in parallel on CPU, skipping already-completed runs.

Covers:
  Block A: Gram-metric Onsager PSD + SO(3)-invariant chemistry-modulated multi-weight models (setting f)
  Block B: Fixed-kinematics (fixcW) ablations across settings (a), (b), (e), (f) + KLTC-C-sym on (e)
  Block C: Generic control-affine Neural ODE (NODE-affine) + fixed time-varying GRU baselines (GRU-rate, GRU-K)
  Block D: Missing 3rd seed (seed=2) for every 2-seed run across all directories
"""
import concurrent.futures
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def tag_path(out_dir, model, n, seed):
    # Match scripts/train.py filename convention
    from lnnqgp.models import build
    m = build(model, n)
    tag = f"{model.replace(':', '-')}_n{m.n}_s{seed}"
    return os.path.join(out_dir, tag + ".json")


def build_jobs(blocks=("A", "B", "C", "D")):
    jobs = []

    def add(model, n, seeds, data, out, eta="const"):
        for s in seeds:
            jobs.append((model, n, s, data, out, str(eta)))

    ETA_LL = "0.198"
    D_RTA = ("results/dataset.npz", "results/runs", "const")
    D_DIFF = ("results/dataset_diff.npz", "results/runs_diff", "const")
    D_ETAT = ("results/dataset_etaT.npz", "results/runs_etaT", "T")
    D_NONRS = ("results/dataset_nonrs.npz", "results/runs_nonrs", "const")
    D_COUP = ("results/dataset_coupled.npz", "results/runs_coupled", "const")
    D_LL = ("results/dataset_llqcd.npz", "results/runs_llqcd", ETA_LL)
    D_LL_ST = ("results/dataset_llqcd_static.npz", "results/runs_llqcd_static", ETA_LL)
    D_LL_MG = ("results/dataset_llqcd_multigeom.npz", "results/runs_llqcd_multigeom", ETA_LL)
    D_LL_MS = ("results/dataset_llqcd_multigeom_static.npz", "results/runs_llqcd_multigeom_static", ETA_LL)
    D_LL_REV = ("results/dataset_llqcd_rev.npz", "results/runs_llqcd_rev", ETA_LL)
    D_LL_C05 = ("results/dataset_llqcd_chem0.5.npz", "results/runs_llqcd_chem0.5", ETA_LL)
    D_LL_C2 = ("results/dataset_llqcd_chem2.npz", "results/runs_llqcd_chem2", ETA_LL)
    D_REV = ("results/dataset_rev.npz", "results/runs_rev", "const")
    D_COUP_REV = ("results/dataset_coupled_rev.npz", "results/runs_coupled_rev", "const")

    if "B" in blocks:
        # Block B: Fixed-kinematics ablations + symmetric K on setting (e) & setting (f) splits
        for n in (2, 3):
            add("KLTC-phys-lin-fixcW", n, [0, 1, 2], *D_RTA)
            add("KLTC-phys-lin-fixcW", n, [0, 1, 2], *D_DIFF)
        for n in (3, 5):
            add("KLTC-C-sym-fixcW", n, [0, 1, 2], *D_RTA)
            add("KLTC-C-sym", n, [0, 1, 2], *D_COUP)
            add("KLTC-C-sym-fixcW", n, [0, 1, 2], *D_COUP)
            add("KLTC-C-lin-fixcW", n, [0, 1, 2], *D_COUP)
            for D in (D_LL_MG, D_LL_MS, D_LL_REV, D_LL_C05, D_LL_C2):
                add("KLTC-C-sym-fixcW", n, [0, 1, 2], *D)

    if "C" in blocks:
        # Block C: Control-affine Neural ODE baseline + time-varying GRU baselines
        for D in (D_RTA, D_COUP, D_LL):
            for n in (3, 8):
                add("NODE-affine", n, [0, 1, 2], *D)
            add("GRU-rate", 32, [0, 1, 2], *D)
            add("GRU-K", 32, [0, 1, 2], *D)

    if "D" in blocks:
        # Block D: Missing 3rd seed (seed=2) for every 2-seed run
        add("KLTC-C", 3, [2], *D_RTA)
        for m, n in [("GRU", 32), ("LTC", 8), ("NODE-K", 8), ("KLTC-C", 3)]:
            add(m, n, [2], *D_DIFF)
        for m, n in [("GRU", 32), ("NODE-K", 8)]:
            add(m, n, [2], *D_ETAT)
        for m, n in [("GRU-g0", 32), ("NODE-K-g0", 8)]:
            add(m, n, [2], *D_NONRS)
        for m, n in [("GRU", 32), ("NODE-K", 8), ("KLTC", 1)]:
            add(m, n, [2], *D_COUP)
        for m, n in [("GRU", 32), ("LTC", 8), ("NODE-K", 8)]:
            add(m, n, [2], *D_LL)
        for D in (D_LL_MG, D_LL_REV, D_LL_C05, D_LL_C2, D_REV, D_COUP_REV):
            add("GRU", 32, [2], *D)

    if "A" in blocks:
        # Block A (focused): Gram-metric Onsager PSD + SO(3)-invariant chemistry-modulated multi-weight models
        # KLTC-MWGPK and KLTC-MWGPCK (w2345:a3) already finished on all 6 splits; run KLTC-MWGPM (exact c_k, learned W_k)
        # + remaining KLTC-MWGPMK on main splits
        for model in [
            "KLTC-MWGPK:w2345:a3",
            "KLTC-MWGPCK:w2345:a3",
            "KLTC-MWGPMK:w2345:a3",
            "KLTC-MWGPM:w2345:a3",
        ]:
            for D in (D_LL, D_LL_ST, D_LL_MG, D_LL_MS, D_LL_C05, D_LL_C2):
                add(model, None, [0, 1, 2], *D)

    return jobs


def run_one(job):
    model, n, seed, data, out, eta = job
    cmd = [sys.executable, "scripts/train.py", "--model", model, "--seed", str(seed),
           "--data", data, "--out", out, "--eta", eta]
    if n is not None:
        cmd += ["--n", str(n)]
    env = os.environ.copy()
    env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    env["OMP_NUM_THREADS"] = "1"
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    dt = time.time() - t0
    last = (p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "")
    if p.returncode != 0:
        return False, f"FAIL ({dt:.0f}s) {model} n={n} s={seed} {out}: {p.stderr[-400:]}"
    return True, f"OK   ({dt:.0f}s) {out} | {last}"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", default="A,B,C,D")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, ROOT)
    blocks = tuple(x.strip().upper() for x in args.blocks.split(",") if x.strip())
    all_jobs = build_jobs(blocks)
    todo = []
    for job in all_jobs:
        model, n, seed, data, out, eta = job
        if not os.path.exists(data):
            print(f"SKIP missing dataset: {data}")
            continue
        if not args.force and os.path.exists(tag_path(out, model, n, seed)):
            continue
        todo.append(job)

    print(f"Blocks {blocks}: {len(todo)} jobs to run ({len(all_jobs) - len(todo)} already done), workers={args.workers}", flush=True)
    t_start = time.time()
    ok_cnt = fail_cnt = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (ok, msg) in enumerate(ex.map(run_one, todo), 1):
            if ok:
                ok_cnt += 1
            else:
                fail_cnt += 1
            print(f"[{i:3d}/{len(todo)}] {msg}", flush=True)
    print(f"Finished in {(time.time() - t_start)/60:.1f} min: {ok_cnt} ok, {fail_cnt} failed.", flush=True)
