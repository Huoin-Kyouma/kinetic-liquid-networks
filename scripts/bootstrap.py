"""Paired bootstrap over test trajectories for the ratios quoted in the paper.

Each run log stores the RMSE of every test trajectory ('per_traj_rmse'); all trajectories have the same number of
time steps, so the pooled RMSE is sqrt(mean of per-trajectory MSE). For two models we resample the same
trajectories for both (paired), average the per-trajectory MSE over seeds, and report the 95% interval of the
ratio of pooled RMSEs. Writes results/bootstrap.json.

usage: python scripts/bootstrap.py"""
import glob, json
import numpy as np

B, rng = 4000, np.random.default_rng(0)
COMPARISONS = [  # (run dir, better model, reference model, test set)
    ("runs", "KLTC-phys-lin_n3", "aHydro_n1", "test_gubser"),
    ("runs", "KLTC-phys-lin-fixcW_n3", "aHydro_n1", "test_gubser"),
    ("runs", "KLTC-phys-lin-fixcW_n3", "NODE-affine_n3", "test_gubser"),
    ("runs_diff", "KLTC-phys-lin_n2", "aHydro_n1", "test_gubser"),
    ("runs_diff", "KLTC-phys-lin-fixcW_n2", "aHydro_n1", "test_gubser"),
    ("runs_coupled", "KLTC-C-lin_n5", "TOH_n1", "test_gubser"),
    ("runs_coupled", "KLTC-C_n5", "KLTC-C-lin_n5", "test_gubser"),
    ("runs_coupled", "KLTC-C-sym-fixcW_n3", "TOH_n1", "test_gubser"),
    ("runs_coupled", "KLTC-C-lin-fixcW_n3", "DNMR_n1", "test_synthetic"),
    ("runs_llqcd", "KLTC-C-lin_n5", "RSH_n3", "test_gubser"),
    ("runs_llqcd", "KLTC-C-sym_n5", "RSH_n3", "test_gubser"),
    ("runs_llqcd", "KLTC-C-sym-fixcW_n5", "RSH_n3", "test_gubser"),
    ("runs_llqcd", "KLTC-C-sym-fixcW_n5", "KLTC-C-sym_n5", "test_gubser"),
    ("runs_llqcd", "KLTC-C-sym-fixcW_n5", "NODE-affine_n3", "test_gubser"),
    ("runs_llqcd", "KLTC-MW-w2345-a3_n15", "RSH_n3", "test_gubser"),
    ("runs_llqcd", "KLTC-MWGPCK-w2345-a3_n15", "RSH_n3", "test_gubser"),
    ("runs_llqcd", "KLTC-MWGPMK-w2345-a3_n15", "RSH_n3", "test_gubser"),
    ("runs_llqcd", "KLTC-C-sym_n5", "KLTC-C-lin_n5", "test_gubser"),
    ("runs_llqcd", "KLTC-C-lin_n5", "DNMR_n1", "test_synthetic"),
    ("runs_llqcd", "KLTC-C-sym_n5", "DNMR_n1", "test_synthetic"),
    ("runs_llqcd", "KLTC-C-sym-fixcW_n5", "DNMR_n1", "test_synthetic"),
    ("runs_llqcd", "KLTC-C-sym-fixcW_n5", "KLTC-C-sym_n5", "test_synthetic"),
    ("runs_llqcd", "KLTC-MW-w2345-a3_n15", "DNMR_n1", "test_synthetic"),
    ("runs_llqcd_chem0.5", "KLTC-C-sym-fixcW_n5", "RSH_n3", "test_gubser"),
    ("runs_llqcd_chem0.5", "KLTC-C-sym-fixcW_n5", "DNMR_n1", "test_synthetic"),
    ("runs_llqcd_chem2", "KLTC-C-sym-fixcW_n5", "RSH_n3", "test_gubser"),
    ("runs_llqcd_chem2", "KLTC-C-sym-fixcW_n5", "DNMR_n1", "test_synthetic"),
]


def mse(d, tag, key):
    rs = [json.load(open(f))["results"][key] for f in sorted(glob.glob(f"results/{d}/{tag}_s*.json"))]
    return np.mean([np.asarray(r["per_traj_rmse"]) ** 2 for r in rs], 0)


out = []
for d, a, b, key in COMPARISONS:
    ma, mb = mse(d, a, key), mse(d, b, key)
    idx = rng.integers(0, len(ma), (B, len(ma)))
    ra, rb = np.sqrt(ma[idx].mean(1)), np.sqrt(mb[idx].mean(1))
    ratio = float(np.sqrt(mb.mean() / ma.mean()))
    lo, hi = np.percentile(rb / ra, [2.5, 97.5])
    elo, ehi = np.percentile(ra, [2.5, 97.5])
    out.append(dict(dir=d, model=a, reference=b, test=key, rmse=float(np.sqrt(ma.mean())), rmse_ci=[float(elo), float(ehi)],
                    ratio=ratio, ratio_ci=[float(lo), float(hi)]))
    print(f"{d:14s} {key[5:]:9s} {a:22s} vs {b:16s} ratio {ratio:5.2f}  95% [{lo:.2f}, {hi:.2f}]")
json.dump(out, open("results/bootstrap.json", "w"), indent=1)
