#!/bin/bash
# HISTORICAL: setting (f) on the elastic-only data of the first version; superseded by scripts/sweep_llqcd.sh.
# Round 5: leading-log QCD (Yang-Mills) kinetic theory. eta/s = 0.198 (scripts/calibrate_llqcd.py).
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
T(){ OUTF=$1; shift; [ -f "$OUTF" ] || python scripts/train.py "$@" 2>&1 | tail -1; }
D="--data results/dataset_llqcd.npz --out results/runs_llqcd --eta 0.198"
R=results/runs_llqcd
python scripts/train.py --model DNMR $D | tail -1; python scripts/train.py --model aHydro $D | tail -1
for n in 2 3 5; do python scripts/train.py --model KLTC-phys --name RSH --n $n --epochs 0 $D | tail -1; done
(
 for s in 0 1 2; do
  for n in 2 3; do T $R/KLTC-phys-lin_n${n}_s$s.json --model KLTC-phys-lin --n $n --seed $s $D; done
  T $R/KLTC-C-lin_n3_s$s.json --model KLTC-C-lin --n 3 --seed $s $D
  T $R/KLTC-C_n3_s$s.json --model KLTC-C --n 3 --seed $s $D
 done
) > results/sweep5_a.log &
(
 for s in 0 1 2; do
  T $R/KLTC-phys_n2_s$s.json --model KLTC-phys --n 2 --seed $s $D
  T $R/KLTC-C_n5_s$s.json --model KLTC-C --n 5 --seed $s $D
 done
 for s in 0 1; do
  T $R/GRU_n32_s$s.json --model GRU --n 32 --seed $s $D; T $R/NODE-K_n8_s$s.json --model NODE-K --n 8 --seed $s $D
  T $R/LTC_n8_s$s.json --model LTC --n 8 --seed $s $D
 done
) > results/sweep5_b.log &
wait; echo DONE
