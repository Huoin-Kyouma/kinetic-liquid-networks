#!/bin/bash
# Resume round 4 after the environment restart (only missing runs).
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
T(){ [ -f "$OUTF" ] || python scripts/train.py "$@" 2>&1 | tail -1; }
run(){ OUTF="$1"; shift; T "$@"; }
CPL="--data results/dataset_coupled.npz --out results/runs_coupled"
RTA="--data results/dataset.npz --out results/runs"
DIF="--data results/dataset_diff.npz --out results/runs_diff"
NRS="--data results/dataset_nonrs.npz --out results/runs_nonrs"
(
 for s in 1 2; do run results/runs_coupled/KLTC-C_n3_s$s.json --model KLTC-C --n 3 --seed $s $CPL; run results/runs_coupled/KLTC-C_n2_s$s.json --model KLTC-C --n 2 --seed $s $CPL; done
 for s in 0 1; do run results/runs/KLTC-C_n3_s$s.json --model KLTC-C --n 3 --seed $s $RTA; done
 run results/runs_coupled/KLTC_n1_s1.json --model KLTC --n 1 --seed 1 $CPL
) > results/sweep4b_a.log &
(
 for s in 1 2; do run results/runs_coupled/KLTC-C_n5_s$s.json --model KLTC-C --n 5 --seed $s $CPL; done
 run results/runs_coupled/KLTC-C-lin_n3_s2.json --model KLTC-C-lin --n 3 --seed 2 $CPL
 for s in 0 1; do run results/runs_diff/KLTC-C_n3_s$s.json --model KLTC-C --n 3 --seed $s $DIF; done
 for s in 0 1; do run results/runs_nonrs/GRU-g0_n32_s$s.json --model GRU-g0 --n 32 --seed $s $NRS; run results/runs_nonrs/NODE-K-g0_n8_s$s.json --model NODE-K-g0 --n 8 --seed $s $NRS; done
) > results/sweep4b_b.log &
wait
echo DONE
