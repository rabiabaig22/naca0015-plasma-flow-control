# NACA 0015 Plasma Flow Control

Two-dimensional Computational Fluid Dynamics (CFD) study of active flow control on a **NACA 0015** airfoil ($\text{Re} = 1.5 \times 10^5$) using dielectric barrier discharge (DBD) plasma actuator body forces in **OpenFOAM** (`simpleFoam` with `kOmegaSST` and `pimpleFoam` URANS with `kOmegaSSTLM`), validated against **XFOIL** and paired with a 41-case parameter sweep and surrogate-modeling pipeline.

## Project Status

- **Phase 1 — Completed & Validated:** Completed steady `kOmegaSST` and transitional `kOmegaSSTLM` baseline polars ($\alpha = 0^\circ \to 14^\circ$) against XFOIL (`xfoil_polar.csv`), finalized the $14^\circ$ URANS baseline anchor ($C_L = 0.9404$, $C_D = 0.11276$, $C_M = -0.2256$ at $t = 0.400\text{ s}$), and generated `phase1_validation_polar.png`.
- **Phase 2 — Cloud Archive Ready & Local Validation Active:** `plasma_a12_val` resumed locally while `phase2_plasma_sweep_cloud.tar.gz` (`353M`) is packed and verified for x86 cloud VM execution (`baseline_a16_v00` + 41 plasma configurations across $\alpha \in [12^\circ, 16^\circ]$, $V_{\text{app}} \in [6, 12]\text{ kV}$, $f \in [1, 3]\text{ kHz}$, and $x/c \in [0.03, 0.10]$).

## Phase 1 Baseline Validation Summary ($\text{Re} = 1.5 \times 10^5$)

| $\alpha$ | OpenFOAM SST $C_L$ | OpenFOAM SST-LM $C_L$ | XFOIL $C_L$ | OpenFOAM SST $C_D$ | OpenFOAM SST-LM $C_D$ | XFOIL $C_D$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $0^\circ$ | 0.0000 | -0.0000 | 0.0000 | 0.01694 | 0.01486 | 0.01327 |
| $4^\circ$ | 0.3507 | 0.5226 | 0.6101 | 0.01853 | 0.01716 | 0.01523 |
| $8^\circ$ | 0.6954 | 0.7360 | 0.8831 | 0.02409 | 0.02297 | 0.02115 |
| $10^\circ$ | 0.8445 | 0.7260 | 1.0101 | 0.02928 | 0.03716 | 0.02764 |
| $12^\circ$ | 0.9565 | 1.0727 | 1.1295 | 0.03782 | 0.04296 | 0.03657 |
| $14^\circ$ | 0.9849 | 0.9403 | 0.6532 | 0.05508 | 0.11278 | 0.14192 |

## Key Scripts & Structure

- `phase2_plasma_sweep/` — Sweep manifest (`sweep_manifest.csv`), batch runner (`run_sweep.sh`), `baseline_a16_v00`, and 41 Shyy-force plasma actuator cases.
- `extract_phase2_dataset.py` — Extracts stationary `AVG_WINDOW_S` force coefficients and computes $\Delta C_L$, $\Delta C_D$, and $\Delta(L/D)$ against `BASELINE_URANS`.
- `train_phase2_surrogate.py` / `optimize_plasma_control.py` / `verify_and_append_surrogate.py` — Surrogate training, control optimization, and active-learning verification loop.
- `validate_phase1_polar.py` / `compare_polars.py` / `polar.py` / `stationarity.py` — Phase 1 polar validation and time-series diagnostics.
- `scripts/run_xfoil.sh` / `xfoil_polar.csv` / `xfoil_polar_re1.5e5.txt` — Headless XFOIL reference polar runner and datasets.

## Re = 100,000 C-Grid and Four-Phase Pipeline

Computational Fluid Dynamics (CFD), Physics-Informed Neural Network (PINN) surrogate modeling, and wind-tunnel validation pipeline for Dielectric Barrier Discharge (DBD) plasma stall control on a **NACA 0015** airfoil ($c = 0.10\text{ m}$, $Re = 100,000$) using OpenFOAM (v2412), Gmsh, Python, scikit-learn, and PyTorch.

---

## 1. Physical & Numerical Specifications ($Re = 100,000$)

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| **Airfoil Profile** | NACA 0015 (sharp TE) | Generated via `generate_naca0015.py` |
| **Chord Length ($c$)** | $0.10\text{ m}$ ($100\text{ mm}$) | Span extrusion $\Delta z = 0.01\text{ m}$, $A_{\text{ref}} = 0.001\text{ m}^2$ |
| **Freestream Velocity ($U_\infty$)** | $15.0\text{ m/s}$ | Kinematic viscosity $\nu = 1.5 \times 10^{-5}\text{ m}^2/\text{s}$ |
| **Reynolds Number ($Re$)** | $100,000$ | Transitional / post-stall separation regime |
| **Computational Grid** | Structured 2D C-Grid | `mesh/build_cgrid_2d.py` ($36,500$ hexahedra, $20c$ vertical, $25c$ wake) |
| **Wall Resolution ($y^+$)** | $y^+ < 1.0$ | First-cell height $\Delta y_1 = 2.0 \times 10^{-5}\text{ m}$, growth ratio $1.12$ |
| **Phase 1 Turbulence Model** | $k\text{-}\omega\text{ SST}$ | Steady `simpleFoam` (`2000` iterations, trailing `500`-iteration average) |
| **Phase 2 Transient Solver** | `pimpleFoam` + `fvOptions` | Unsteady baseline and active DBD plasma cases across 8 MPI cores |

---

## 2. Four-Phase Execution Pipeline

### Phase 1: Steady Baseline Aerodynamic Validation ($\alpha \in [0^\circ, 20^\circ]$)
Establishes the unactuated steady polar across `0, 4, 8, 10, 12, 14, 15, 16, 18, 20` deg in `phase1_re100k_sweep/` and benchmarks lift, drag, stall angle, and peak $C_L$ against **NeuralFoil** ($N_{\text{crit}} = 9.0$ and $N_{\text{crit}} = 4.3$).

* `generate_naca0015.py` — Generates NACA 0015 airfoil surface geometry for $c = 0.10\text{ m}$.
* `mesh/build_cgrid_2d.py` — Builds the $36,500$-cell structured C-grid (`y+ < 1.0`).
* `validate_phase1_re100k.py` — Extracts converged $C_L$, $C_D$, $L/D$, and $y^+$ metrics, producing `phase1_re100k_validation_polar.png`.
* `analyze_phase1_re100k_metrics.py` — Computes $\alpha_{\text{stall}}$, $C_{L,\max}$, and pre-stall / full-sweep Mean Absolute Percentage Error (MAPE) against NeuralFoil in `results/phase1_re100k_error_summary.csv`.

---

### Phase 2: Transient DBD Plasma Actuation Sweep (90 Cases)
Simulates unsteady flow separation and plasma-assisted reattachment in `phase2_re100k_sweep/` using `pimpleFoam` with the **Shyy / Jayaraman** phenomenological body-force model via OpenFOAM `fvOptions`:

$$E_0 = \frac{V_{\text{app}}}{d_{\text{gap}}}, \qquad \mathbf{f}_b = \alpha_{\text{coll}}\, \rho_c\, e\, \mathbf{E}(x,y)\,\delta(E > E_b)$$

with dielectric gap $d_{\text{gap}} = 2.0\text{ mm}$, breakdown threshold $E_b = 3.0 \times 10^6\text{ V/m}$ ($V_b = 3.0\text{ kV}$), discharge region $b = 5.0\text{ mm} \times a = 1.5\text{ mm}$, charge density $n_c = 10^{17}\text{ m}^{-3}$, and momentum coefficient:

$$C_\mu = \frac{F'_{b,\text{span}}}{\frac{1}{2}\rho U_\infty^2 c}$$

* **Sweep Matrix (90 Cases):**
  * **6 Transient Baselines:** $\alpha \in \{10^\circ, 12^\circ, 14^\circ, 16^\circ, 18^\circ, 20^\circ\}$ at $V_{\text{app}} = 0\text{ kV}$.
  * **84 Active Plasma Cases:** $\alpha \in [10^\circ, 20^\circ]$, $V_{\text{app}} \in \{7, 9, 11, 13, 15\}\text{ kV}$, frequency $f \in \{1000, 2000, 3000\}\text{ Hz}$, and placement $x/c \in \{0.03, 0.05, 0.10\}$.
* **Scripts:**
  * `generate_phase2_plasma_sweep.py` — Builds all 90 case directories, `fvOptions` force fields, `manifest.json`, and `phase2_re100k_sweep/run_sweep.sh`.
  * `extract_phase2_re100k_dataset.py` — Computes analytical $C_\mu$ and baseline-paired gains ($\Delta C_L, \Delta C_D, \Delta(L/D)$) into `results/phase2_re100k_ml_dataset.csv`.

---

### Phase 3: PINN & Surrogate Modeling
Trains and evaluates multi-output surrogates predicting $(C_L, C_D)$ from $(\alpha, V_{\text{app}}, f, x/c, C_\mu)$ via 5-fold cross-validation (`train_phase3_pinn_surrogate.py`):

* **Gaussian Process Regressor (GPR):** Matérn-$5/2$ + `WhiteKernel` (`scikit-learn`).
* **Multi-Layer Perceptron (MLP):** Feedforward `tanh` baseline (`scikit-learn`).
* **`AeroPlasmaPINN` (`PyTorch`):** Residual baseline + plasma-increment network with automatic differentiation (`torch.autograd.grad`) enforcing zero actuation below breakdown ($V_{\text{app}} \le 3.0\text{ kV}$), post-stall lift-gain monotonicity ($\partial C_L / \partial V_{\text{app}} \ge 0$ for $\alpha \ge 12^\circ, V_{\text{app}} > V_b$), and physical drag bounds.
* **Outputs (`results/phase3_surrogate_models/`):** `aero_plasma_pinn.pt`, `sklearn_surrogates.joblib`, `phase3_cv_metrics.json`, and `phase3_pinn_surrogate_response.png`.

---

### Phase 4: Wind-Tunnel Experimental Validation Matrix
Defines a 30-run experimental test protocol (`results/phase4_wind_tunnel_template.csv`) for a $100\text{ mm}$ NACA 0015 model with endplates ($D \ge 1.5c$) at $Re = 100,000$ across five blocks (`WT-A01..A10` baseline polar, `WT-B01..B06` post-stall voltage sweep, `WT-C01..C06` $x/c$ placement sweep, `WT-D01..D03` frequency sweep, and `WT-E01..E06` deep-stall recovery), evaluated against CFD and surrogate predictions in `compare_phase4_wind_tunnel.py`.

---

## 3. Repository Structure

```text
naca0015-baseline/
├── generate_naca0015.py                 # NACA 0015 geometry generator (c = 0.10 m)
├── mesh/
│   └── build_cgrid_2d.py                # Structured C-grid generator (36,500 hex cells, y+ < 1)
├── validate_phase1_re100k.py            # Phase 1 steady polar validation & plotting
├── analyze_phase1_re100k_metrics.py     # Phase 1 stall, peak Cl & MAPE summary
├── generate_phase2_plasma_sweep.py      # Phase 2 90-case Shyy plasma sweep generator
├── extract_phase2_re100k_dataset.py     # Phase 2 C_mu & ΔCl / ΔCd dataset extractor
├── train_phase3_pinn_surrogate.py       # Phase 3 GPR, MLP & AeroPlasmaPINN training
├── compare_phase4_wind_tunnel.py        # Phase 4 30-run wind-tunnel comparison script
└── results/
    ├── neuralfoil_ref_re100k.csv        # NeuralFoil reference polars (Ncrit = 9 & 4.3)
    ├── phase1_re100k_error_summary.csv  # Phase 1 CFD vs. NeuralFoil error table
    ├── phase2_re100k_ml_dataset.csv     # Phase 2 extracted CFD + C_mu dataset
    ├── phase4_wind_tunnel_template.csv  # Phase 4 30-run wind-tunnel log template
    └── phase3_surrogate_models/         # Saved PINN, GPR/MLP models & CV metrics

---

## 4. Automated Continuous Sweep & Surrogate Pipeline (`phase2_re100k_sweep/`)

To support unattended multi-day execution of the 90-case $Re = 100,000$ sweep, `phase2_re100k_sweep/` includes a self-updating modeling, uncertainty-quantification, and GitHub synchronization loop:

- `run_sweep.sh` — Sequential 8-MPI-rank `pimpleFoam` batch runner writing `DONE` markers as cases reach $t = 0.25\text{ s}$.
- `build_modeling_dataset.py` — Extracts stationary window-averaged ($t \in [0.15, 0.25]\text{ s}$) $C_l$, $C_d$, and $C_l/C_d$ metrics into `phase2_modeling_dataset.csv`.
- `train_surrogate.py` & `predict_surrogate.py` — Trains a heteroscedastic PyTorch ensemble with 90% split-conformal calibration (`conformal_q90`) and ranks 816 design points by uncertainty-penalized Lower Confidence Bound (LCB).
- `plot_surrogate_polars.py` — Generates full-range and zoomed aerodynamic polar + uncertainty figures (`surrogate_artifacts/surrogate_aerodynamic_polars*.png` and `.pdf`).
- `run_phase2_pipeline.sh` — Orchestrates dataset ingestion, surrogate retraining, polar figure rendering, and conditional commits/pushes to `cgrid-baseline` every 30 minutes.
