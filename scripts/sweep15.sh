#!/bin/bash
# HISTORICAL: setting (f) on the elastic-only data of the first version; superseded by scripts/sweep_llqcd.sh.
# Round 15 (review): symmetric collision network with exact kinematic source (fixc) or exact kinematics (fixcW).
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
run(){ for s in 0 1 2; do for n in 3 5; do T --model $1 --n $n --seed $s --data results/dataset_llqcd.npz --out results/runs_llqcd --eta 0.198
  T --model $1 --n $n --seed $s --data results/dataset_llqcd_static.npz --out results/runs_llqcd_static --eta 0.198; done; done; }
run KLTC-C-sym-fixc > results/sweep15_a.log &
run KLTC-C-sym-fixcW > results/sweep15_b.log &
wait; echo DONE
