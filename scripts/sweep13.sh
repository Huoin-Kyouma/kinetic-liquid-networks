#!/bin/bash
# HISTORICAL: setting (f) on the elastic-only data of the first version; superseded by scripts/sweep_llqcd.sh.
# Round 13: symmetric positive-semidefinite collision matrix (Onsager + H-theorem) on all LL-QCD datasets.
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
run(){ for s in 0 1 2; do for n in 3 5; do T --model KLTC-C-sym --n $n --seed $s --data $1 --out $2 --eta 0.198; done; done; }
( run results/dataset_llqcd.npz results/runs_llqcd; run results/dataset_llqcd_static.npz results/runs_llqcd_static ) > results/sweep13_a.log &
( run results/dataset_llqcd_multigeom.npz results/runs_llqcd_multigeom; run results/dataset_llqcd_multigeom_static.npz results/runs_llqcd_multigeom_static ) > results/sweep13_b.log &
wait; echo DONE
