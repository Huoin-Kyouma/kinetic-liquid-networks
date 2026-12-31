#!/bin/bash
# Round 14 (review): third-order hydrodynamics baseline everywhere; Navier--Stokes-tail penalty for the
# symmetric collision network in leading-log QCD (setting-f runs moved to scripts/sweep_llqcd.sh).
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
(
 T --model TOH --data results/dataset.npz --out results/runs
 T --model TOH --data results/dataset_diff.npz --out results/runs_diff
 T --model TOH --data results/dataset_etaT.npz --out results/runs_etaT --eta T
 T --model TOH --data results/dataset_nonrs.npz --out results/runs_nonrs
 T --model TOH --data results/dataset_nonrs.npz --out results/runs_nonrs_fromRS   # untrained: same as evaluating on non-RS states
 T --model TOH --data results/dataset_coupled.npz --out results/runs_coupled
) > results/sweep14_a.log &
wait; echo DONE
