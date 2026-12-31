#!/bin/bash
# HISTORICAL: setting (f) on the elastic-only data of the first version; superseded by scripts/sweep_llqcd.sh.
# Round 10 (diagnostic): train on Bjorken + 48 random uniaxial flows, test on Gubser (still unseen)
# and on 32 held-out random flows. Separates data identifiability from architecture.
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
D="--data results/dataset_llqcd_multigeom.npz --out results/runs_llqcd_multigeom --eta 0.198"
T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
T --model DNMR $D; T --model aHydro $D
( for s in 0 1 2; do T --model KLTC-C-lin --n 3 --seed $s $D; T --model KLTC-MWRP:w2345:a3 --seed $s $D; done ) > results/sweep10_a.log &
( for s in 0 1 2; do T --model KLTC-MW:w345:a3 --seed $s $D; T --model KLTC-C --n 5 --seed $s $D; done; for s in 0 1; do T --model GRU --n 32 --seed $s $D; done ) > results/sweep10_b.log &
wait; echo DONE
