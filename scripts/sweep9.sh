#!/bin/bash
# HISTORICAL: setting (f) on the elastic-only data of the first version; superseded by scripts/sweep_llqcd.sh.
# Round 9: multi-weight networks with hidden-moment supervision (training only; tests score chi).
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
D="--data results/dataset_llqcd.npz --out results/runs_llqcd --eta 0.198"
T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
( for s in 0 1 2; do T --model KLTC-MWRP:w2345:a3 --aux 0.3 --seed $s $D; T --model KLTC-MWRP:w345:a3 --aux 0.3 --seed $s $D; T --model KLTC-MW:w345:a3 --aux 0.3 --seed $s $D; done ) > results/sweep9_a.log &
( for s in 0 1 2; do T --model KLTC-MWRP:w2345:a3 --aux 1.0 --seed $s $D; T --model KLTC-MWRKP:w2345:a3 --aux 0.3 --seed $s $D; done ) > results/sweep9_b.log &
wait; echo DONE
