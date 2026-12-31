<div align="center">

# Structure-Preserving Learning of Relativistic Kinetic Collision Operators
### Geometry Transfer and Completely Monotone Shear Response (`lnnqgp`)


[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)](pyproject.toml)
[![JAX](https://img.shields.io/badge/Framework-JAX%20%2B%20Optax-9b5de5)](lnnqgp/models.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-d35400)](LICENSE)

[**Correspondence**](#correspondence) · [**Architecture**](#kinetic-liquid-networks) · [**Quickstart**](#quickstart) · [**Six Benchmark Settings**](#results-across-six-benchmark-settings) · [**Leading-Log QCD & Audits**](#leading-log-qcd-and-diagnostic-audits) · [**Reproducing the Paper**](#reproducing-all-results) · [**Citation**](#citation)

</div>

---

<p align="center">
  <img src="docs/assets/architecture.png" width="96%" alt="Kinetic ODE architecture schematic">
</p>
<div align="center">

_**Structure-preserving kinetic ODE architecture (`KLTC`).** Angular moments $`h_0 = \chi, h_1, \dots, h_{n-1}`$ evolve under a $`\sigma`$-gated free-streaming operator (affine in the local shear rate $`\sigma(t)`$, with exact resolved couplings $`M`$ and an approximate RS boundary closure on the highest mode) and a $`\sigma`$-independent collision operator vanishing at equilibrium. The readout $`\chi`$ enters exact energy–momentum conservation, and Landau matching returns $`T = \varepsilon^{1/4}`$ to set the physical clock $`\tau_R = 5(\eta/s)/T`$. Blue blocks are fixed by physics; orange blocks are learned from physical initialisations._

</div>

---

## Overview

Plasmas with the same energy density and shear stress need not share the same momentum distribution. During the first $`\text{fm}/c`$ of a relativistic heavy-ion collision, momentum-dependent scattering isotropises soft and hard gluons on different timescales, so energy-weighted moment hierarchies fail to close. Classical hydrodynamic closures—such as Müller–Israel–Stewart (MIS), DNMR second-order hydrodynamics, third-order hydrodynamics, and anisotropic hydrodynamics (`aHydro`)—fix an assumed collision kernel in advance. Conversely, generic sequence models (GRUs, Neural ODEs, off-the-shelf LTCs) fit trajectories in a single flow geometry accurately yet fail by one to two orders of magnitude when evaluated on an unseen geometry where the shear rate changes sign.

This repository accompanies the manuscript *"Structure-preserving learning of relativistic kinetic collision operators: geometry transfer and completely monotone shear response"* (release `v1.0.0`). Building on the structural analogy between the uniaxial relativistic Boltzmann moment hierarchy and **liquid time-constant (LTC) networks**, **`lnnqgp`** constructs compact structure-preserving kinetic ODEs that infer effective collision dynamics from boost-invariant (**Bjorken**) flow alone and transfer zero-shot to sign-changing (**Gubser** and **random uniaxial**) flows across six kinetic benchmark settings—up to leading-log elastic Yang–Mills Fokker–Planck scattering (both with additive/positivity-preserving chemical proxies and in the pure elastic gluon-number-conserving limit).

---

<a id="correspondence"></a>
## The Boltzmann $\leftrightarrow$ LTC Correspondence

For massless particles in any homogeneous uniaxial conformal flow with velocity-gradient expansion rate $`\theta(t)`$ and shear tensor $`\sigma^{ij} = \sigma(t)\,\mathrm{diag}(-\tfrac{1}{2}, -\tfrac{1}{2}, 1)`$, expanding the normalised angular energy distribution $`F(u, t) = \varepsilon_{\text{norm}}^{-1}\int_0^\infty \frac{dp\,p^3}{2\pi^2} f(p, u, t) = \varepsilon \sum_{\ell\text{ even}} g_\ell P_\ell(u)`$ ($`g_0 = 1`$, $`u = \cos\angle(\mathbf{p}, \hat{\mathbf{s}})`$) separates isotropic redshift from angular deformation exactly:

$$
\frac{d\ln\varepsilon}{dt} = -\frac{4}{3}\theta - 2\sigma\chi, \qquad \frac{dg_\ell}{dt} = \sigma\big[(Mg)_\ell + 2\chi g_\ell\big] + \mathcal{C}_\ell[g], \qquad \chi = \frac{g_2}{10} = \frac{P_s - \varepsilon/3}{\varepsilon + P}.
$$

For a harmonic-diagonal collision kernel $`\mathcal{C}_\ell[g] = -(r_\ell / \tau_R)\, g_\ell`$, this system bears a direct structural analogy with a continuous-time liquid time-constant (LTC) neural ODE $`\dot{x}_i = -[1/\tau_i + f_i(\mathbf{x}, I)]x_i + f_i(\mathbf{x}, I)A_i`$:

| Relativistic Kinetic Theory | Liquid Time-Constant Analogy | Physical Role |
| :--- | :--- | :--- |
| Even Legendre moment $`g_\ell`$ ($`\ell = 2, 4, \dots`$) | Hidden state $`h_i`$ ($`h_0 = \chi`$) | Angular anisotropy degrees of freedom |
| Microscopic relaxation time $`\tau_R / r_\ell`$ | Leak time constant $`\tau_i`$ | Damping of non-hydrodynamic modes |
| Kinematic tridiagonal matrix $`M_{\ell m}`$ | Weight matrix $W$ and drive $\mathbf{c}$ | Exact resolved collisionless couplings |
| Local shear rate $\sigma(t)$ | Scalar external input $I(t)$ | Enters affinely; gates free streaming |
| Quadratic streaming term $2\sigma\chi g_\ell$ | State- & input-gated conductance | Fixed by $`(Mg)_0 = -2\chi`$ (energy conservation) |
| One-mode truncation ($n = 1$, $`g_4 = 0`$) | 1-mode kinetic ODE | Exact **DNMR** second-order hydrodynamics |
| Romatschke–Strickland closure of $`g_{2n+2}`$ | Boundary input $`\mathbf{b}(h_0)`$ | **Anisotropic hydrodynamics (`aHydro`)** at $n = 1$ |

<p align="center">
  <img src="docs/assets/transfer_problem.png" width="90%" alt="Out-of-geometry transfer problem">
</p>
<div align="center">

_**The out-of-geometry transfer regime.** (a) Bjorken flow ($`\sigma > 0`$) redshifts longitudinal momenta into an oblate state ($`\chi < 0`$), whereas Gubser flow at de Sitter time $`\rho > 0`$ ($`\sigma < 0`$) compresses into a prolate state ($`\chi > 0`$). (b) Models trained exclusively on Bjorken flow never observe $`\sigma < 0`$; preserving the collisionless free-streaming reparametrisation symmetry $`\lambda = \int \sigma\,dt`$ requires a vector field affine in $`\sigma`$._

</div>

---

## Kinetic Liquid Networks

Each single-weight kinetic ODE evolves $n$ moment states $`\mathbf{h} = (h_0, \dots, h_{n-1})^\top`$ ($`h_0 = \chi`$) coupled to exact energy–momentum conservation:

$$
\dot{\mathbf{h}} = \sigma\Big[\mathbf{c} + W\mathbf{h} + 2h_0\mathbf{h} + \mathcal{N}(\mathbf{h}) + \mathbf{b}(h_0)\Big] - \frac{1}{\tau_R}\Big[K\mathbf{h} + \mathcal{N}_c(\mathbf{h}) - \mathcal{N}_c(\mathbf{0})\Big], \qquad \tau_R = \frac{5(\eta/s)}{T}, \quad T = \varepsilon^{1/4}.
$$

For momentum-dependent scattering in **leading-log Yang–Mills kinetic theory**, where energy-weighted angular moments do not close, the state extends to multi-weight angular moments $`g_\ell^{(k)}`$ ($`F_k(u) = \int dp\,p^k f`$, $`k \in \{2, 3, 4, 5\}`$ or IR-regular $`k \in \{3, 4, 5\}`$) and isotropic chemistry variables $`r_k = \ln[F_{k,0} / F_{k,0}^{\text{BE}}(T)]`$. Near equilibrium, the linearised Boltzmann collision operator is self-adjoint and dissipative in the **Bose–Einstein equilibrium Gram metric**:

$$
\mathsf{G}_{ij} = \alpha_i\alpha_j\,\Gamma(k_i + k_j - 1)\,\zeta(k_i + k_j - 2), \qquad \alpha_i = \big[10\,\Gamma(k_i + 1)\,\zeta(k_i + 1)\big]^{-1}, \qquad \mathbf{c}_2 = -\frac{1}{\alpha_{k=3}} \mathsf{G}\,\mathbf{e}_{k=3}.
$$

Parametrising each harmonic collision block as $`K_\ell(\mathbf{r}) = \mathsf{G}^{1/2}\tilde{L}_\ell D_\ell(\mathbf{r})\tilde{L}_\ell^\top \mathsf{G}^{-1/2}`$ with lower-triangular Cholesky factor $`\tilde{L}_\ell`$ and positive diagonal chemistry gate $`D_\ell(\mathbf{r})`$ ($`D_\ell(\mathbf{0}) = I`$) guarantees **isotropic-subspace invariance, linear harmonic decoupling, equilibrium Onsager reciprocity, linearised entropy dissipation, and complete monotonicity of the sign-reversed shear-response function $`-\mathcal{R}(t)`$** (equivalently $`\mathcal{R}(t)/\mathcal{R}(0)`$), realising $`\tau_\pi T/(\eta/s) \ge 5`$ whenever the active shear block is strictly positive definite.

### Implemented Models (`lnnqgp/models.py`)

| Model Tag | Category | Free Params | Exact Resolved Kin. | Linear Harmonic Decoupling | Onsager PSD & Monotone $-\mathcal{R}(t)$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `NS`, `MIS`, `DNMR`, `TOH` | RTA hydrodynamic closures | 0 | — | $\checkmark$ | Single-rate ($`\tau_\pi T/(\eta/s) = 5`$) |
| `LL-DNMR`, `LL-BRSSS` | Leading-log 2nd-order hydro | 0 | — | $\checkmark$ | Single-rate ($`\tau_\pi T/(\eta/s) = 6.33`$) |
| `aHydro`, `RSH` ($n = 2, 3, 5$) | Untrained RS-closed hierarchies | 0 | $\checkmark$ | $\checkmark$ | Single-rate ($`\tau_\pi T/(\eta/s) = 5`$) |
| `MW-Galerkin` / `MW-Gal-Occ` | Analytical linearised / occupancy-rescaled Galerkin | 0 | $\checkmark$ | $\checkmark$ | **$\checkmark$ (exact projected $\eta/s, \tau_\pi$)** |
| `MLC` | Learned moment closure (`r_l = 1` fixed) | $1185\text{–}1217$ | $\checkmark$ | $\checkmark$ | Single-rate ($`\tau_\pi T/(\eta/s) = 5`$) |
| `GRU`, `NODE`, `LTC` | Generic sequence / continuous-time baselines | $263\text{–}3553$ | $\times$ | $\times$ | $\times$ |
| `NODE-affine` | Control-affine Neural ODE ($\sigma$-split) | $2632\text{–}3367$ | $\times$ | $\times$ | $\times$ |
| `KLTC-phys-lin-fixcW` | Minimal diagonal ODE (exact kinematics) | $n$ ($2\text{–}3$) | $\checkmark$ | $\checkmark$ | Single-rate |
| `KLTC-C-lin` / `KLTC-C` | Single-weight effective $K$ / collision MLP | $21\text{–}1468$ | Init. at $M$ | $\times$ | Unconstrained spectrum |
| `KLTC-C-sym-fixcW` | Symmetric PSD $`K = LL^\top`$, exact $`( \mathbf{c}, W )`$ | $n(n+1)/2$ ($6\text{–}15$) | $\checkmark$ | $\times$ | **$\checkmark$ (effective single-weight)** |
| `KLTC-MW` | Unconstrained multi-weight ($k = 2\text{–}5$) | $157\text{–}273$ | Init. at $`M^{(k)}`$ | $\times$ | $\times$ |
| `KLTC-MWGPK` | Constant Bose–Einstein Gram-PSD | $36$ | $\checkmark$ | $\checkmark$ | **$\checkmark$ (exact by construction)** |
| `KLTC-MWGPCK` / `KLTC-MWGPMK` | Gram-PSD + scalar / mode chemistry gate | $45$ / $72$ | $\checkmark$ | $\checkmark$ | **$\checkmark$ (exact by construction)** |
| `KLTC-MWGPCK-cons` | Gram-PSD + exact gluon-number conservation | $45$ | $\checkmark$ | $\checkmark$ | **$\checkmark$ ($\mathbf{e}_{k=2}^\top K_0 = \mathbf{0}$)** |
| `MWGPMK-K2Lock` | IR-regular ($k=3\text{–}5$) equilibrium-$K_2$-locked | $43$ | $\checkmark$ | $\checkmark$ | **$\checkmark$ (exact projected $\eta/s, \tau_\pi$)** |

---

## Quickstart

### Installation

```bash
git clone https://github.com/Huoin-Kyouma/kinetic-liquid-networks.git
cd kinetic-liquid-networks
pip install -e ".[dev]"
pytest -q                    # runs the automated physics & architecture unit tests
```

### Minimal Python Example

```python
import jax
import jax.numpy as jnp
import numpy as np
from lnnqgp import Hierarchy, bjorken, gubser, build, simulate, n_params
from lnnqgp.data import make_gubser

# 1. Ground-truth kinetic solver: small-angle Fokker-Planck scattering on unseen Gubser flow
rng = np.random.default_rng(0)
hier = Hierarchy(n_modes=32, kernel="diff")
gubser_test = make_gubser(n=16, rng=rng, hier=hier, eta=0.2)
batch = {k: jnp.asarray(gubser_test[k]) for k in ("chi", "lneps", "a", "ath", "asg", "g0")}

# 2. Build a 5-mode, 15-parameter exact-kinematics symmetric collision ODE (K = L L^T)
model = build("KLTC-C-sym-fixcW", n=5)
params = model.init(jax.random.PRNGKey(0))
print(f"{model.name}: {n_params(params)} trainable collision parameters")

# 3. Integrate coupled moment + energy-conservation equations with fourth-order Runge-Kutta
chi_pred, lneps_pred = simulate(model, params, batch, eta_s=0.2)
rmse = float(jnp.sqrt(jnp.mean((chi_pred - batch["chi"]) ** 2)))
print(f"Untrained RS-hierarchy Gubser RMSE: {rmse:.5f}")
```

To train any model on Bjorken flow and evaluate zero-shot transfer on Gubser and random uniaxial flows:

```bash
python scripts/build_data.py rta diff
python scripts/train.py --data results/dataset_diff.npz --out results/runs_diff --model KLTC-phys-lin-fixcW --n 2 --seed 0
```

---

## Results Across Six Benchmark Settings

All learned models are trained on **Bjorken flow alone**, selected strictly by Bjorken validation loss, and evaluated zero-shot on **Gubser flow** and **random uniaxial flows** (which include negative shear, $\sigma < 0$).

<p align="center">
  <img src="docs/assets/attractor_transfer.png" width="94%" alt="Hydrodynamic attractor and transfer to Gubser flow">
</p>
<div align="center">

_**Attractor evolution and out-of-geometry transfer in setting (a) (RTA).** Pressure ratio $`P_s/P = 1 + 4\chi`$ on Bjorken training trajectories (top) and unseen Gubser trajectories (bottom). All three models capture the Bjorken attractor; once the shear rate changes sign in Gubser flow, the GRU departs qualitatively while the two-mode structure-preserving ODE tracks exact kinetic theory across all Knudsen numbers._

</div>

### Summary of Unseen Gubser Transfer (`RMSE of chi x 10^-3`, Trained on Bjorken Flow Only)

| Benchmark Setting | What It Tests | DNMR | `aHydro` | `RSH` ($n=3$) | Control-Affine NODE | GRU | Structure-Preserving ODE (params) | Key Takeaway |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **(a) RTA** ($`\eta/s = 0.2`$) | Exact baseline | 5.31 | 1.62 | 0.14 | 26.4 | 132.0 | 0.30 (15) / 0.65 (3, exact kin.) | Untrained `RSH` $n=5$ best (0.02) |
| **(b) Angular diffusion** | Unknown non-hydro rates | 3.36 | 0.72 | 2.17 | — | 134.4 | **0.05** (8) / **0.09** (2, exact kin.) | **$7.6\text{–}13.6\times$** over closures |
| **(c) RTA, $`\eta/s(T)`$** | Broken conformal scaling | 4.43 | 1.26 | 0.09 | — | 132.7 | 0.25 (15) | Untrained `RSH` $n=5$ best (0.01) |
| **(d) RTA, non-RS initial** | Bimodal & cone/ring states | 4.64 | 3.16 | 0.24 | — | 128.6 | 0.54 (15) | Untrained `RSH` $n=5$ best (0.03) |
| **(e) Non-diagonal nonlinear** | Synthetic mode coupling | 22.01 | 18.06 | 17.23 | 32.8 | 121.2 | 2.95 (55) / 3.10 (6, exact kin.) / **2.33** (`KLTC-C`) | **$5.1\text{–}6.8\times$** over closures |
| **(f) Leading-log QCD** | Momentum-dependent $`\propto I_a/p^2`$ | 15.12 | 15.02 | 14.69 | 28.8 | 117.2 | **2.63** (15, sym.) / **5.0–5.9** (Gram-PSD) | Pure elastic: **$3\text{–}6\times$** over `LL-DNMR`/Galerkin |

---

## Leading-Log QCD and Diagnostic Audits

In leading-log Yang–Mills kinetic theory (`lnnqgp/llqcd.py`), small-angle elastic gluon scattering with Bose enhancement and self-consistent $`I_a, I_b`$ functionals isotropises momentum shells at rate $`\propto I_a / p^2`$, evaluated in the **pure elastic gluon-number-conserving limit** ($`\mathcal{C}_{\text{chem}} \equiv 0`$) as well as with **positivity-preserving gain–loss** and **additive** chemical relaxation proxies.

- **Macroscopic information loss (`scripts/npb_audit_part7_outliers_and_paired_fig.py`):** Paired strictly positive initial states sharing identical $`(\varepsilon, \chi, g_\ell)`$ but differing in radial occupancy diverge substantially under pure elastic scattering; single-weight and macroscopically initialised models predict zero split, whereas supplying initial radial moments to `MWGPCK-cons` captures the separation.
- **Analytical closures vs. collision learning:** Under gain–loss chemical relaxation, zero-parameter occupancy-rescaled Galerkin (`MW-Gal-Occ`) matches or outperforms learned Gram-metric models (leading both Gubser and random flows at $`N_u = 24`$). In pure elastic Yang–Mills flows with deepening radial under-occupation, chemistry-modulated Gram-metric models (`MWGPCK`, `MWGPCK-cons`, `MWGPMK-K2Lock`) cut errors by factors of $`3\text{–}6\times`$ over `LL-DNMR`, bare Galerkin, and `MW-Gal-Occ`—with rankings invariant on paired $`N_u = 24`$ and clean-subset ($`|\varepsilon_{\text{neg}}|/\varepsilon \le 1\%`$) audits.
- **Complete-Jacobian Kubo response & harmonic decoupling (`scripts/network_response.py`, `scripts/npb_audit_part1.py`):** Computes $`K_{\text{eff}} = K + \partial\mathcal{N}_c/\partial\mathbf{h}|_{\mathbf{h}=0}`$ and $`\mathbf{c}_{\text{eff}} = \partial\dot{\mathbf{h}}/\partial\sigma|_0`$ via `jax.jacfwd` (reference discrete leading-log benchmark: $`\eta/s = 0.199`$, $`\tau_\pi T/(\eta/s) = 6.33`$), separating effective single-weight models ($`5\text{–}9\%`$ unphysical $`\ell = 4 \to 2`$ shear leakage) from strictly block-diagonal Gram-PSD multi-weight models ($`0\%`$ leakage).
- **IR regularity, conservation laws & identifiability (`scripts/npb_audit_part2.py`–`part6_physics_checks.py`):** Confirms the $`q_{\min}^{-1}`$ infrared-domain divergence of $`\varphi_{k=2}(x)=\alpha_2`$ vs. finite convergence for $`k \ge 3`$, audits exact gluon-number conservation ($`\mathbf{e}_{k=2}^\top K_0 = \mathbf{0}`$) against the curved $`\mu < 0`$ Bose–Einstein equilibrium manifold, quantifies omitted $`O(a^2)`$ scalar–angular coupling, and runs exact trajectory-Jacobian SVD sensitivity and pressure-bound checks.

<p align="center">
  <img src="docs/assets/paired_iso.png" width="96%" alt="Information lost under macroscopic coarse-graining in pure elastic Yang-Mills scattering">
</p>
<div align="center">

_**Paired iso-$(\varepsilon,\chi)$ coarse-graining test in pure elastic Yang–Mills scattering.** Two under-occupied initial spectra share identical energy density, shear stress, and energy-weighted angular moments $`g_\ell(0)`$, yet their shear evolution diverges sharply (black solid vs. dashed). Single-weight and macroscopically initialised models predict a single identical curve (orange dotted), while `MWGPCK-cons` captures the separation from the initial radial moments (teal solid and dashed)._

</div>

<p align="center">
  <img src="docs/assets/npb_conservation_ir.png" width="96%" alt="Infrared-cutoff scaling and gluon-number conservation">
</p>
<p align="center">
  <img src="docs/assets/npb_diagnostics.png" width="96%" alt="Harmonic decoupling, shear relaxation spectrum, and trajectory-Jacobian SVD audits">
</p>
<p align="center">
  <img src="docs/assets/linear_response.png" width="92%" alt="Near-equilibrium Kubo shear response">
</p>

---

## Repository Structure

```text
kinetic-liquid-networks/
├── lnnqgp/                     # Core JAX + SciPy physics & structure-preserving ODE package
│   ├── flows.py                # Bjorken, Weyl-rescaled Gubser, and random uniaxial conformal flows
│   ├── kinetic.py              # 32-moment relativistic Boltzmann hierarchy (RTA, diffusion, coupled)
│   ├── exact_rta.py            # Exact Bjorken & Gubser RTA integral-equation reference solvers
│   ├── llqcd.py                # Finite-volume / spectral leading-log Yang-Mills kinetic solver
│   ├── multiweight.py          # Multi-weight hierarchy, Bose-Einstein Gram matrix & Schur complement
│   ├── models.py               # Closures, GRUs, Neural ODEs, LTCs, and Gram-PSD Kinetic ODEs (JAX)
│   ├── data.py                 # Trajectory dataset builders for settings (a)-(e)
│   └── data_llqcd.py           # Leading-log Yang-Mills trajectory & static-relaxation builders
├── scripts/                    # Experiment sweeps, Kubo & structural audits, figures, and tables
│   ├── reproduce_all.sh        # Master end-to-end reproduction script (--quick for unit tests)
│   ├── train.py                # Adam + cosine-decay RK4 trainer with validation & bound checks
│   ├── run_revision_experiments.py  # Exact-kinematics, Gram-PSD, chemistry & control-affine runs
│   ├── linear_response.py      # Direct Kubo linear-response benchmark of the leading-log solver
│   ├── network_response.py     # Complete-Jacobian shear-impulse Kubo audit across architectures
│   ├── npb_audit_part1.py ... npb_audit_part7_outliers_and_paired_fig.py
│   │                           # P4 decoupling, SVD, fine-grid, PosChem/elastic, IR-Galerkin,
│   │                           # K2-locked, conservation, step-size, Nu=24/40 & paired-state audits
│   ├── fig_*.py, interpret.py  # Publication figure generators
│   └── table_*.py, sweep*.sh   # Table generators and training sweep scripts
├── ekt/                        # External full-AMY QCD Effective Kinetic Theory ingestion adapter
├── tests/                      # Automated unit tests (conservation laws, limits, Gram PSD, audits)
├── results/                    # Lightweight summary JSONs and Markdown benchmark tables
└── docs/assets/                # High-resolution publication figures for documentation
```

---

## Reproducing All Results

1. **Run the automated unit tests** (verifies ideal, free-streaming, and Navier–Stokes limits, exact RTA integral-equation agreement to $`\le 5\times 10^{-5}`$, discrete elastic number and energy conservation to machine precision, DNMR and `aHydro` identities, Bose–Einstein Gram source identity, linear harmonic decoupling, complete-Jacobian linearisation, complete monotonicity of $`-\mathcal{R}(t)`$, equilibrium-manifold tangent alignment, and discrete-vs-continuum Gram checks):
   ```bash
   bash scripts/reproduce_all.sh --quick
   ```
2. **Reproduce all datasets, training sweeps, structural audits, tables, and figures end-to-end:**
   ```bash
   bash scripts/reproduce_all.sh
   ```
   *(Settings `(a)`–`(e)` datasets build in ~4 minutes and train in ~1 minute per run on CPU; the leading-log Yang–Mills PDE dataset builds in ~2 hours on 2 CPU cores.)*
3. **External full-AMY QCD Effective Kinetic Theory trajectories:** See [`ekt/README.md`](ekt/README.md) for the one-command CSV/JSON ingestion and benchmark pipeline (`ekt/run_benchmark.sh`).

---

## Citation

If you use this codebase, please cite:

```bibtex
@software{Khan2026KineticLiquidNetworks,
  author  = {Khan, Maaz},
  title   = {Kinetic Liquid Networks (lnnqgp)},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/Huoin-Kyouma/kinetic-liquid-networks}
}
```

## License

Released under the [MIT License](LICENSE).
