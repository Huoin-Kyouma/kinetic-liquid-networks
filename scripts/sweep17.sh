#!/bin/bash
# Round 17 (review): learned linear collision matrix in every setting (universality figure), n = 3 and 5, so that
# the number of neurons can be chosen by Bjorken validation as for every other architecture.
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
(
 for s in 0 1 2; do for n in 3 5; do
  T --model KLTC-C-lin --n $n --seed $s --data results/dataset.npz --out results/runs
  T --model KLTC-C-lin --n $n --seed $s --data results/dataset_diff.npz --out results/runs_diff
 done; done
) > results/sweep17_a.log &
(
 for s in 0 1 2; do for n in 3 5; do
  T --model KLTC-C-lin --n $n --seed $s --data results/dataset_etaT.npz --out results/runs_etaT --eta T
  T --model KLTC-C-lin --n $n --seed $s --data results/dataset_nonrs.npz --out results/runs_nonrs
 done; T --model KLTC-C-lin --n 5 --seed $s --data results/dataset_coupled.npz --out results/runs_coupled; done
) > results/sweep17_b.log &
wait; echo DONE
