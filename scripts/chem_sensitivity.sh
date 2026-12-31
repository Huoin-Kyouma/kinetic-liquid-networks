#!/bin/bash
# Sensitivity of setting (f) to the number-changing rate: tau_chem = 0.5 and 2 tau_R (main text: 1).
# Same seeds and sizes as results/dataset_llqcd.npz. ~5 h on 2 cores.
cd "$(dirname "$0")/.."
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for C in 0.5 2; do
  [ -f results/dataset_llqcd_chem$C.npz ] || LNNQGP_CHEM=$C python -c "from lnnqgp.data_llqcd import build_llqcd as b; b('results/dataset_llqcd_chem$C.npz')"
  LNNQGP_CHEM=$C python scripts/calibrate_llqcd.py > results/calibrate_llqcd_chem$C.log
done
for C in 0.5 2; do
  ETA=$(tail -1 results/calibrate_llqcd_chem$C.log | awk '{print $3}')
  D="--data results/dataset_llqcd_chem$C.npz --out results/runs_llqcd_chem$C --eta $ETA"
  T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
  for m in DNMR TOH aHydro; do T --model $m $D; done
  T --model KLTC-phys --name RSH --n 3 --epochs 0 $D
  ( for s in 0 1 2; do for n in 3 5; do T --model KLTC-C-sym --n $n --seed $s $D; T --model KLTC-C-lin --n $n --seed $s $D; done
      T --model KLTC-C --n 5 --seed $s $D; done ) > results/sweep_chem${C}_a.log &
  ( for s in 0 1 2; do T --model KLTC-MW:w2345:a3 --seed $s $D; T --model MLC --n 3 --seed $s $D
      for n in 1 2 3; do T --model KLTC-phys-lin --n $n --seed $s $D; done; done
    for s in 0 1; do T --model GRU --n 32 --seed $s $D; done ) > results/sweep_chem${C}_b.log &
  wait
done
echo DONE
