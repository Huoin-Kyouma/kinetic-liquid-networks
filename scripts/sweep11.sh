#!/bin/bash
# Round 11: learned-closure baseline (ML moment closure) in all settings.
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
(
 for s in 0 1 2; do for n in 2 3; do
  T --model MLC --n $n --seed $s --data results/dataset.npz --out results/runs
  T --model MLC --n $n --seed $s --data results/dataset_diff.npz --out results/runs_diff
  T --model MLC --n $n --seed $s --data results/dataset_etaT.npz --out results/runs_etaT --eta T
 done; done
) > results/sweep11_a.log &
(
 for s in 0 1 2; do for n in 2 3; do
  T --model MLC --n $n --seed $s --data results/dataset_nonrs.npz --out results/runs_nonrs
  T --model MLC --n $n --seed $s --data results/dataset_coupled.npz --out results/runs_coupled
 done; done
) > results/sweep11_b.log &
wait; echo DONE
