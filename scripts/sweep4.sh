#!/bin/bash
# Round 4: KLTC with a learned collision network (non-diagonal / nonlinear kernels).
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
CPL="--data results/dataset_coupled.npz --out results/runs_coupled"
RTA="--data results/dataset.npz --out results/runs"
DIF="--data results/dataset_diff.npz --out results/runs_diff"
(
 for s in 0 1 2; do T --model KLTC-C --n 3 --seed $s $CPL; T --model KLTC-C --n 2 --seed $s $CPL; done
 for s in 0 1; do T --model KLTC-C --n 3 --seed $s $RTA; done
) > results/sweep4_a.log &
sleep 1
while pgrep -f sweep3.sh > /dev/null; do sleep 10; done
(
 for s in 0 1 2; do T --model KLTC-C-lin --n 3 --seed $s $CPL; T --model KLTC-C --n 5 --seed $s $CPL; done
 for s in 0 1; do T --model KLTC-C --n 3 --seed $s $DIF; done
) > results/sweep4_b.log &
wait
echo DONE
