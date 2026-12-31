#!/bin/bash
# usage: scripts/sweep.sh SEED [EPOCHS]
SEED=$1; EP=${2:-3000}
run(){ python scripts/train.py --model $1 --n $2 --seed $SEED --epochs $EP 2>&1 | tail -1; }
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
( run KLTC 1; run KLTC 2; run KLTC 3; run KLTC 5; run KLTC-lin 3 ) &
( run GRU 32; run NODE 8; run NODE-K 8; run LTC 8; run LTC-K 8 ) &
wait
