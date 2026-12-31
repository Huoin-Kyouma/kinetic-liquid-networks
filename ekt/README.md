# Running the benchmark on full QCD effective kinetic theory (AMY)

The leading-log QCD kinetic theory in `lnnqgp/llqcd.py` runs here: Yang–Mills small-angle elastic scattering with Bose enhancement and self-consistent screening. Full QCD EKT goes further. It uses complete AMY 2↔2 matrix elements with screening and LPM-resummed 1↔2 splitting/merging (Arnold–Moore–Yaffe; Kurkela–Zhu; Almaalol–Kurkela–Strickland; Du–Schlichting). As far as we could find, no implementation that evolves Bjorken or Gubser flow is publicly released. This directory therefore turns *external* trajectories into our benchmark with one command.

## What we need from an EKT code
For each trajectory, write one CSV and one JSON file (format in `ingest_ekt.py`):

```
time,eps,PL            # tau (Bjorken) or rho (Gubser) or t (custom flow), energy density, longitudinal pressure
1.0,....,....
```
```json
{"geometry": "bjorken", "g0": [g2, g4, g6, g8, g10, g12], "dof": 16}
```
`g0` (optional but recommended) holds the initial Legendre moments of the energy-weighted angular distribution, F(u) = ∫ dp p³ f(p, u), normalised to g₀ = 1. Give the raw g_ℓ (not divided by 10); the ingest checks g₂/10 against χ₀ from ε and P_L and refuses inconsistent input. Missing higher moments are completed from the Romatschke–Strickland state with the same χ₀.

**Minimum dataset (Bjorken only, which existing EKT codes already do):**
| split | trajectories | content |
|---|---|---|
| `train/` | ~100–250 | Bjorken; initial Knudsen number w₀ = τ₀T₀/(η/s) spanning ~0.25–10; RS-like and CGC-like initial states |
| `val/` | ~30–60 | same distribution, different seeds |
| `test_bjorken/` | ~60–120 | held-out initial states, including families **not** used in training |

**Strongly recommended for QCD-like kinetics (see paper, multi-weight section):** a *second geometry*. With leading-log QCD, Bjorken data alone predict Gubser flow well but general flows only 1.3–1.9× better than the physics closures; adding ~50 trajectories of random uniaxial flows to training makes the best learned model 11× better than the best physics closure on unseen Gubser flow and 10× on unseen random flows. Provide `train_extra/` (merged into the training split by `ingest_ekt.py`; any `train_*/` or `val_*/` directory is merged likewise) (e.g. ~50 custom uniaxial flows with `theta,sigma` columns, or a second Gubser window) and `test_gubser/` (Gubser flow, any 2D grid in (p, cos θ)), or `test_custom/` with `theta,sigma` columns for any homogeneous uniaxial flow. For a Bjorken code, Gubser flow only needs the expansion term changed:
```
C_exp[f] = -(p_z/tau) d f/d p_z          (Bjorken)
→  in de Sitter time rho, the two transverse directions redshift at rate tanh(rho) and the
   longitudinal one is static:   d_rho f = tanh(rho) [ p_perp d f/d p_perp ]  + C[f]
```
(In our notation every uniaxial flow is ∂_t f = θ/3 · p∂_p f + σ[(3/2)p_z∂_{p_z} − ½ p∂_p] f + C[f], with θ = 2tanh ρ and σ = −(2/3)tanh ρ for Gubser.)

Time and memory: Almaalol et al. used a 250 × 2000 (p, cos θ) grid. A few hundred trajectories take a few hundred core-hours with the full AMY kernel, which is feasible on a small cluster allocation.

## Run
```
python ekt/ingest_ekt.py EKT_DIR results/dataset_ekt.npz     # convert
python ekt/calibrate_eta.py results/dataset_ekt.npz train     # eta/s from the late-time NS tail
ekt/run_benchmark.sh EKT_DIR ekt "0 1 2"                      # all baselines + kinetic liquid networks
```
`tests/test_ekt_ingest.py` checks the whole path end to end. It writes RTA trajectories in this exact format (physical units, 16 gluon dofs), ingests them, and recovers η/s = 0.2 to within 3%.
