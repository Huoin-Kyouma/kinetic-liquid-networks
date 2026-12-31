#!/usr/bin/env bash
# End-to-end reproduction of all datasets, training sweeps, linear-response audits,
# physics validation scripts, tables, and figures.
#
# Usage:
#   bash scripts/reproduce_all.sh --quick   # run the automated physics & architecture unit tests
#   bash scripts/reproduce_all.sh           # full reproduction of all 6 settings, audits, tables, and figures
set -euo pipefail

echo "=== [1/5] Running automated physics & architecture test suite ==="
python -m pytest -q
if [[ "${1:-}" == "--quick" ]]; then
  echo "Quick check passed."
  exit 0
fi

echo "=== [2/5] Generating ground-truth kinetic datasets & baseline sweeps (settings a-e) ==="
python scripts/build_data.py rta diff etaT nonrs coupled
bash scripts/sweep0.sh
for s in 0 1 2 3 4; do bash scripts/sweep.sh "$s"; done
bash scripts/sweep2.sh
bash scripts/sweep3.sh
bash scripts/sweep4.sh
bash scripts/sweep11.sh
bash scripts/sweep14.sh
bash scripts/sweep17.sh
python scripts/eval_transfer.py results/runs results/dataset_nonrs.npz results/runs_nonrs_fromRS
python scripts/make_reverse.py
bash scripts/sweep16.sh

echo "=== [3/5] Generating leading-log QCD datasets & sweeps (setting f) ==="
bash scripts/build_llqcd_all.sh
bash scripts/sweep_llqcd.sh
bash scripts/chem_sensitivity.sh

echo "=== [4/5] Running exact-kinematics, Gram-metric, Kubo & structural physics audits ==="
python scripts/run_revision_experiments.py
python scripts/kubo_subsample.py
python scripts/test_recovery_lbfgs.py
python scripts/test_nonrs_llqcd.py
python scripts/network_response.py
python scripts/bootstrap.py
python scripts/npb_audit_part1.py
python scripts/npb_audit_part2.py
python scripts/npb_audit_part3ab.py
python scripts/npb_audit_part3c.py
python scripts/npb_audit_part4a_kubo_stability.py
python scripts/npb_audit_part4b_poschem_elastic.py
python scripts/npb_audit_part5a_ir_galerkin_and_nonlinear.py
python scripts/npb_audit_part5a_k2lock.py
python scripts/npb_audit_part5b_conservation_and_stats.py
python scripts/npb_audit_part5c_timestep_and_tails.py
python scripts/npb_audit_part6_physics_checks.py
python scripts/npb_audit_part7_outliers_and_paired_fig.py

echo "=== [5/5] Generating all manuscript tables and figures ==="
python scripts/report.py
python scripts/table_ablation.py
python scripts/table_llqcd_main.py
python scripts/table_reverse.py
python scripts/table_response.py
python scripts/table_chem.py
python scripts/table_llqcd_nonrs.py
python scripts/table_recovery.py
python scripts/interpret.py
python scripts/fig_universality.py
python scripts/fig_response.py
python scripts/fig_npb_diagnostics.py
echo "All experiments, audits, tables, and figures reproduced."
