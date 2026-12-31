#!/bin/bash
# HISTORICAL: setting (f) on the elastic-only data of the first version; superseded by scripts/sweep_llqcd.sh.
# Round 12: training with static-relaxation trajectories added (identifiability of the relaxation spectrum).
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
run(){ # $1 data  $2 out
 for s in 0 1 2; do
  T --model KLTC-C-lin --n 3 --seed $s --data $1 --out $2 --eta 0.198
  T --model KLTC-phys-lin --n 1 --seed $s --data $1 --out $2 --eta 0.198
  T --model KLTC-MWRP:w345:a3 --seed $s --data $1 --out $2 --eta 0.198
  T --model KLTC-MW:w345:a3 --seed $s --data $1 --out $2 --eta 0.198
  T --model KLTC-MWRKP:w345:a3 --seed $s --data $1 --out $2 --eta 0.198
  T --model MLC --n 3 --seed $s --data $1 --out $2 --eta 0.198
  T --model KLTC-C --n 5 --seed $s --data $1 --out $2 --eta 0.198
 done
 for m in aHydro DNMR; do T --model $m --data $1 --out $2 --eta 0.198; done
}
run results/dataset_llqcd_static.npz results/runs_llqcd_static > results/sweep12_a.log &
run results/dataset_llqcd_multigeom_static.npz results/runs_llqcd_multigeom_static > results/sweep12_b.log &
wait; echo DONE
