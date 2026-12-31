#!/bin/bash
# Round 16 (review): reverse transfer -- train/select on Gubser flow, test on Bjorken, random and held-out Gubser.
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
A="--data results/dataset_rev.npz --out results/runs_rev"
E="--data results/dataset_coupled_rev.npz --out results/runs_coupled_rev"
# setting (f) reverse runs: scripts/sweep_llqcd.sh
(
 for D in "$A" "$E"; do for m in DNMR TOH aHydro; do T --model $m $D; done
   T --model KLTC-phys --name RSH --n 3 --epochs 0 $D; done
 for s in 0 1 2; do
   T --model KLTC-phys-lin --n 3 --seed $s $A; T --model KLTC-phys-lin --n 2 --seed $s $A; T --model MLC --n 3 --seed $s $A
   T --model KLTC-phys-lin --n 3 --seed $s $E; T --model KLTC-C-lin --n 3 --seed $s $E; T --model KLTC-C-sym --n 3 --seed $s $E
 done
 for s in 0 1; do T --model GRU --n 32 --seed $s $A; done
) > results/sweep16_a.log &
(
 for s in 0 1 2; do
   T --model MLC --n 3 --seed $s $E
 done
 for s in 0 1; do T --model GRU --n 32 --seed $s $E; done
) > results/sweep16_b.log &
wait; echo DONE
