#!/bin/bash
# Runs used in the paper that the numbered rounds below do not produce (round 0, settings a-e).
# Untrained models (NS, RSH) take seconds; KLTC-lin n=1 is the three-parameter network of Sec. "Physical content".
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
RTA="--data results/dataset.npz --out results/runs"
DIF="--data results/dataset_diff.npz --out results/runs_diff"
ETA="--data results/dataset_etaT.npz --out results/runs_etaT --eta T"
T --model NS $RTA
for d in "$RTA" "$DIF" "$ETA"; do for n in 2 3 5; do T --model KLTC-phys --name RSH --n $n --epochs 0 $d; done; done
for s in 0 1 2 3 4; do T --model KLTC-lin --n 1 --seed $s $RTA; done
echo DONE
