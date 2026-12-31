#!/bin/bash
# Round 3 (referee-driven): no-MLP ablation, non-RS initial states, non-diagonal nonlinear kernel.
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
RTA="--data results/dataset.npz --out results/runs"
DIF="--data results/dataset_diff.npz --out results/runs_diff"
ETA="--data results/dataset_etaT.npz --out results/runs_etaT --eta T"
NRS="--data results/dataset_nonrs.npz --out results/runs_nonrs"
CPL="--data results/dataset_coupled.npz --out results/runs_coupled"
for d in "$NRS" "$CPL"; do
  T --model aHydro $d; T --model DNMR $d
  for n in 2 3 5; do T --model KLTC-phys --name RSH --n $n --epochs 0 $d; done
done
(
 for s in 0 1 2; do for n in 2 3; do T --model KLTC-phys-lin --n $n --seed $s $RTA; T --model KLTC-phys-lin --n $n --seed $s $DIF; T --model KLTC-phys-lin --n $n --seed $s $ETA; done; done
 for s in 0 1 2; do T --model KLTC-phys --n 2 --seed $s $NRS; T --model KLTC-phys --n 3 --seed $s $NRS; T --model KLTC-phys-lin --n 3 --seed $s $NRS; done
) > results/sweep3_a.log &
(
 for s in 0 1 2; do for n in 2 3 5; do T --model KLTC-phys --n $n --seed $s $CPL; done; T --model KLTC-phys-lin --n 3 --seed $s $CPL; T --model KLTC-phys-wr --n 3 --seed $s $CPL; done
 for s in 0 1; do T --model GRU --n 32 --seed $s $CPL; T --model NODE-K --n 8 --seed $s $CPL; T --model KLTC --n 1 --seed $s $CPL; done
 for s in 0 1; do T --model GRU-g0 --n 32 --seed $s $NRS; T --model NODE-K-g0 --n 8 --seed $s $NRS; done
) > results/sweep3_b.log &
wait
echo DONE
