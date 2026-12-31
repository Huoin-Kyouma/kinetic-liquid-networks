# Benchmark Summary Artifacts

This directory tracks lightweight summary JSON and Markdown outputs referenced in the manuscript and Supplementary Material:

- `results_table.md` — aggregated transfer RMSE (`chi x 10^-3`) across all six kinetic benchmark settings (`(a)`–`(f)`).
- `linear_response.json` — reference discrete leading-log equilibrium shear and `l = 4` Kubo response (`40x16` and `56x24` grids; `tau_pi T / (eta/s) = 6.33`).
- `bootstrap.json` — 95% paired-bootstrap transfer ratios across held-out test trajectories.
- `chem_sensitivity.json` — fourfold chemical relaxation rate scan (`tau_chem / tau_R in {0.5, 1, 2}`).
- `kubo_subsample.json` — Bjorken subsample Kubo response stability across 80% training subsamples.
- `llqcd_nonrs_eval.json` — zero-shot stress test on bimodal/ring and chemically imbalanced (`r_2(0) != 0`) leading-log states.
- `recovery_lbfgs.json` — perturbed-initialisation L-BFGS-B transport-coefficient recovery (`kappa_l(0) in [0.3, 3.0]`, true and `2x`-miscalibrated assumed `eta/s`).
- `interpretation.json` — learned diagonal relaxation ratios `kappa_l` across settings `(a)`–`(d)`.
- `npb_audit_part3c.json`, `npb_audit_part4b_elastic_chem.json`, `npb_audit_part5a.json`, `npb_audit_part5a_k2lock.json`, `npb_audit_part5c.json`, `npb_audit_part6.json`, `npb_audit_part7.json` — compact summary outputs for the grid-refinement, gain–loss and pure elastic Yang–Mills, infrared-cutoff / nonlinear-closure, temporal step-size / negative-tail, paired `N_u = 24` / outlier `N_u = 40`, equilibrium-manifold, nonlinear scalar–angular coupling, paired iso-`(eps, chi)`, and discrete-vs-continuum Gram audits (Supplementary Tables S18–S25).

Raw trajectory datasets (`results/dataset*.npz`) and trained model checkpoints (`results/runs*/`) are omitted from git to keep the repository lightweight and can be regenerated end-to-end via `bash scripts/reproduce_all.sh`.
