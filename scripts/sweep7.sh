#!/bin/bash
# HISTORICAL: setting (f) on the elastic-only data of the first version; superseded by scripts/sweep_llqcd.sh.
# Round 7: rotation-invariant multi-weight networks (collision operator mixes weights only within a harmonic).
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
D="--data results/dataset_llqcd.npz --out results/runs_llqcd --eta 0.198"
T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
(
 for s in 0 1 2; do T --model KLTC-MWRK:w345:a3 --seed $s $D; T --model KLTC-MWRK:w3:a3 --seed $s $D; T --model KLTC-MWRK-nl:w345:a3 --seed $s $D; done
) > results/sweep7_a.log &
(
 for s in 0 1 2; do T --model KLTC-MWRK:w2345:a3 --seed $s $D; T --model KLTC-MWR:w345:a3 --seed $s $D; done
) > results/sweep7_b.log &
wait; echo DONE
