#!/bin/bash
# Full benchmark on ingested external (e.g. QCD EKT) data.
# usage: ekt/run_benchmark.sh IN_DIR NAME [SEEDS]
#   IN_DIR : directory with train/ val/ test_*/ CSV+JSON trajectories (see ekt/ingest_ekt.py)
#   NAME   : tag, e.g. ekt_amy  -> results/dataset_NAME.npz, results/runs_NAME/
set -e
IN=$1; NAME=$2; SEEDS=${3:-"0 1 2"}
cd "$(dirname "$0")/.."
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
python ekt/ingest_ekt.py "$IN" results/dataset_$NAME.npz
ETA=$(python ekt/calibrate_eta.py results/dataset_$NAME.npz train | awk '{print $3}')
echo "using eta/s = $ETA"
D="--data results/dataset_$NAME.npz --out results/runs_$NAME --eta $ETA"
T(){ python scripts/train.py "$@" 2>&1 | tail -1; }
T --model DNMR $D; T --model aHydro $D
for n in 2 3 5; do T --model KLTC-phys --name RSH --n $n --epochs 0 $D; done
for s in $SEEDS; do
  for n in 2 3; do T --model KLTC-phys-lin --n $n --seed $s $D; done
  for n in 3 5; do T --model KLTC-C --n $n --seed $s $D; done
  T --model KLTC-C-lin --n 3 --seed $s $D
  T --model GRU --n 32 --seed $s $D; T --model NODE-K --n 8 --seed $s $D
done
python scripts/report.py > /dev/null
echo "tables: results/results_table.md ; runs: results/runs_$NAME"
