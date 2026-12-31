#!/bin/bash
# Setting (f), leading-log QCD with number-changing processes: every run used in the paper, in one script.
# Replaces the setting-(f) parts of sweeps 5-16. Requires scripts/build_llqcd_all.sh. ~3 h on 2 cores.
# Two parallel streams; headline models first.
cd "$(dirname "$0")/.."
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
ETA=0.198                                   # lnnqgp.data_llqcd.ETA_S_LL (scripts/calibrate_llqcd.py)
T(){
 local f=""; for a in "$@"; do case $a in results/dataset*.npz) f=$a;; esac; done
 # wait until the data set exists and has not been modified for a minute (lets this run while data are built)
 while [ ! -f "$f" ] || [ $(( $(date +%s) - $(stat -c %Y "$f") )) -lt 60 ]; do sleep 30; done
 python scripts/train.py "$@" --eta $ETA 2>&1 | tail -1; }
F="--data results/dataset_llqcd.npz --out results/runs_llqcd"
S="--data results/dataset_llqcd_static.npz --out results/runs_llqcd_static"
M="--data results/dataset_llqcd_multigeom.npz --out results/runs_llqcd_multigeom"
MS="--data results/dataset_llqcd_multigeom_static.npz --out results/runs_llqcd_multigeom_static"
R="--data results/dataset_llqcd_rev.npz --out results/runs_llqcd_rev"
untrained(){   # closures and untrained hierarchies (seconds)
 for D in "$F" "$S" "$M" "$MS" "$R"; do for m in DNMR TOH aHydro; do T --model $m $D; done; done
 for n in 2 3 5; do T --model KLTC-phys --name RSH --n $n --epochs 0 $F; done
 T --model KLTC-phys --name RSH --n 3 --epochs 0 $R
}
stream_a(){
 for s in 0 1 2; do for n in 3 5; do T --model KLTC-C-sym --n $n --seed $s $F; T --model KLTC-C-lin --n $n --seed $s $F; done; done
 for s in 0 1 2; do for n in 3 5; do T --model KLTC-C-sym --n $n --seed $s $S; done; T --model KLTC-C-lin --n 3 --seed $s $S; done
 for s in 0 1 2; do for n in 2 3; do T --model MLC --n $n --seed $s $F; done; T --model MLC --n 3 --seed $s $S; done
 for s in 0 1 2; do for n in 1 2 3; do T --model KLTC-phys-lin --n $n --seed $s $F; done; T --model KLTC-phys --n 2 --seed $s $F; done
 for s in 0 1 2; do for n in 3 5; do T --model KLTC-C --n $n --seed $s $F; done; done
 for s in 0 1 2; do for n in 3 5; do T --model KLTC-C-sym --n $n --seed $s $M; T --model KLTC-C-sym --n $n --seed $s $MS; done
   T --model KLTC-C-lin --n 3 --seed $s $M; T --model KLTC-C-lin --n 3 --seed $s $MS; T --model KLTC-C --n 5 --seed $s $M; T --model KLTC-C --n 5 --seed $s $MS
   T --model KLTC-C --n 5 --seed $s $S; T --model MLC --n 3 --seed $s $MS
   for D in "$S" "$M" "$MS"; do T --model KLTC-phys-lin --n 1 --seed $s $D; done; done
 for s in 0 1 2; do for n in 3 5; do for v in KLTC-C-sym-fixc KLTC-C-sym-fixcW; do T --model $v --n $n --seed $s $F; T --model $v --n $n --seed $s $S; done
   T --model KLTC-C-sym --n $n --ns 1 --seed $s $F; T --model KLTC-C-sym --n $n --ns 1 --seed $s $S; done; done
}
stream_b(){
 for s in 0 1; do T --model GRU --n 32 --seed $s $F; done
 for s in 0 1 2; do T --model KLTC-MW:w345:a3 --seed $s $F; T --model KLTC-MW:w345:a3 --seed $s $S; T --model KLTC-MW:w345:a3 --seed $s $M; T --model KLTC-MW:w345:a3 --seed $s $MS; done
 for s in 0 1 2; do T --model KLTC-C-lin --n 3 --seed $s $R; for n in 3 5; do T --model KLTC-C-sym --n $n --seed $s $R; done; T --model MLC --n 3 --seed $s $R; done
 for s in 0 1; do T --model GRU --n 32 --seed $s $R; T --model GRU --n 32 --seed $s $M; T --model NODE-K --n 8 --seed $s $F; T --model LTC --n 8 --seed $s $F; done
 for s in 0 1 2; do
   T --model KLTC-MWRP:w345:a3 --seed $s $F; T --model KLTC-MWRP:w345:a3 --seed $s $S; T --model KLTC-MWRP:w345:a3 --seed $s $MS
   T --model KLTC-MWRKP:w345:a3 --seed $s $F; T --model KLTC-MWRKP:w345:a3 --seed $s $S; T --model KLTC-MWRKP:w345:a3 --seed $s $MS
   T --model KLTC-MWRP:w2345:a3 --seed $s $F; T --model KLTC-MWRP:w2345:a3 --seed $s $M
   T --model KLTC-MW:w2345:a3 --seed $s $F; T --model KLTC-MW:w3:a3 --seed $s $F; T --model KLTC-MW:w345:a2 --seed $s $F
   T --model KLTC-MW-nl:w345:a3 --seed $s $F; T --model KLTC-MWR:w345:a3 --seed $s $F
   T --model KLTC-MWRK:w345:a3 --seed $s $F; T --model KLTC-MWRK:w3:a3 --seed $s $F; T --model KLTC-MWRK-nl:w345:a3 --seed $s $F
   T --model KLTC-MWRK:w2345:a3 --seed $s $F
   T --model KLTC-MWRP:w2345:a3 --aux 0.3 --seed $s $F; T --model KLTC-MWRP:w345:a3 --aux 0.3 --seed $s $F
   T --model KLTC-MW:w345:a3 --aux 0.3 --seed $s $F; T --model KLTC-MWRP:w2345:a3 --aux 1.0 --seed $s $F
   T --model KLTC-MWRKP:w2345:a3 --aux 0.3 --seed $s $F
 done
}
stream_a > results/sweep_llqcd_a.log & stream_b > results/sweep_llqcd_b.log &
wait; untrained > results/sweep_llqcd_c.log
wait; echo DONE
