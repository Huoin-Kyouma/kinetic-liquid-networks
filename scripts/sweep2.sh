#!/bin/bash
# Round 2: physics-initialised KLTC, aHydro, and universality datasets.
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
RTA="--data results/dataset.npz --out results/runs"
DIF="--data results/dataset_diff.npz --out results/runs_diff"
ETA="--data results/dataset_etaT.npz --out results/runs_etaT --eta T"
for d in "$RTA" "$DIF" "$ETA"; do T --model aHydro $d; T --model DNMR $d; T --model MIS $d; done
(
 for s in 0 1 2 3 4; do T --model KLTC-phys --n 1 --seed $s $RTA; T --model KLTC-phys --n 3 --seed $s $RTA; done
 for s in 0 1 2 3 4; do T --model KLTC-phys --n 2 --seed $s $DIF; T --model KLTC-phys --n 3 --seed $s $DIF; done
 for s in 0 1 2; do T --model KLTC-phys --n 3 --seed $s $ETA; T --model KLTC --n 1 --seed $s $ETA; done
) > results/sweep2_a.log &
(
 for s in 0 1 2 3 4; do T --model KLTC-phys --n 2 --seed $s $RTA; done
 for s in 0 1 2; do T --model KLTC --n 1 --seed $s $DIF; T --model KLTC-phys --n 1 --seed $s $DIF; done
 for s in 0 1; do T --model GRU --n 32 --seed $s $DIF; T --model NODE-K --n 8 --seed $s $DIF; T --model LTC --n 8 --seed $s $DIF; done
 for s in 0 1 2; do T --model KLTC-phys --n 2 --seed $s $ETA; done
 for s in 0 1; do T --model GRU --n 32 --seed $s $ETA; T --model NODE-K --n 8 --seed $s $ETA; done
) > results/sweep2_b.log &
wait
echo DONE
