# NACA 0015 Plasma Flow Control

# NACA 0015 Active Flow Control via DBD Plasma Actuation ($Re = 100,000$)

Computational Fluid Dynamics (CFD), Physics-Informed Neural Network (PINN) surrogate modeling, and wind-tunnel validation pipeline for Dielectric Barrier Discharge (DBD) plasma stall control on a **NACA 0015** airfoil ($c = 0.10\text{ m}$, $Re = 100,000$) using **OpenFOAM (v2412)**, **Gmsh**, **Python**, **scikit-learn**, and **PyTorch**.

---

## Project Status (Milestone 1 — Full `15 kV` Polar Complete)

- **Phase 1 — Completed & Validated:** Steady $k\text{-}\omega\text{ SST}$ baseline polar ($\alpha \in [0^\circ, 20^\circ]$) validated against **NeuralFoil** ($N_{\text{crit}} = 9.0$ and $4.3$) on a $36,500$-cell structured C-grid ($y^+ < 1.0$).
- **Phase 2 — Milestone 1 Complete (`N = 18` Real URANS Runs; Active Sweep In Progress):** Completed all 6 unsteady `pimpleFoam` baselines ($0\text{ kV}$, $\alpha \in \{10^\circ, 12^\circ, 14^\circ, 16^\circ, 18^\circ, 20^\circ\}$) and all 12 maximum-authority ($15\text{ kV}$) plasma runs across the entire angle-of-attack range. High-authority `13 kV` and `11 kV` star-sweep runs are actively executing via the automated continuous pipeline (`phase2_re100k_sweep/`).
- **Phase 3 & Phase 4 — Infrastructure Ready:** `AeroPlasmaPINN` training (`train_phase3_pinn_surrogate.py`) and 30-run wind-tunnel validation scripts (`compare_phase4_wind_tunnel.py`) staged for full Phase 2 dataset completion.

---

## Milestone 1 Benchmark: Unactuated (`0 kV`) vs. Max-Authority Plasma (`15 kV`)

Stationary window-averaged ($t \in [0.15, 0.25]\text{ s}$) URANS aerodynamic coefficients comparing unactuated flow against leading-edge ($1\text{ kHz}, x/c = 0.03$) and downstream ($2\text{ kHz}, x/c = 0.05$) Shyy DBD plasma actuation:

| $\alpha$ | Unactuated $\overline{C_L}$ | Unactuated $\overline{C_D}$ | Unactuated $\overline{C_L}/\overline{C_D}$ | Best $15\text{ kV}$ $\overline{C_L}$ | Best $15\text{ kV}$ $\overline{C_D}$ | Best $15\text{ kV}$ $\overline{C_L}/\overline{C_D}$ | Best Setting | Buffeting (`std_cl`) Change | Flow Control Regime |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **$10^\circ$** | $0.9352$ | $0.0445$ | **$21.00$** | $0.3858$ | $0.0715$ | $5.40$ ($-74.3\%$) | `2 kHz @ x/c=0.05` | $0.0006 \to 0.0279$ | Attached flow (avoid actuation) |
| **$12^\circ$** | $1.1261$ | $0.2782$ | $4.05$ | $0.6443$ | $0.1030$ | **$6.26$ ($+54.6\%$)** | **`1 kHz @ x/c=0.03`** | $0.1686 \to 0.0295$ (**$-82.5\%$**) | **Post-stall reattachment** |
| **$14^\circ$** | $0.9110$ | $0.3417$ | $2.67$ | $0.6329$ | $0.1190$ | **$5.32$ ($+99.5\%$)** | **`1 kHz @ x/c=0.03`** | $0.3266 \to 0.0166$ (**$-94.9\%$**) | **Peak efficiency recovery ($2.0\times$)** |
| **$16^\circ$** | $0.9067$ | $0.3517$ | $2.58$ | $0.7472$ | $0.1731$ | **$4.32$ ($+67.5\%$)** | **`1 kHz @ x/c=0.03`** | $0.4502 \to 0.0455$ (**$-89.9\%$**) | **Deep-stall wake stabilization** |
| **$18^\circ$** | $1.1950$ | $0.4439$ | **$2.69$** | $0.8946$ | $0.4348$ | $2.06$ ($-23.6\%$) | `2 kHz @ x/c=0.05` | $0.2666 \to 0.3634$ | Momentum authority ceiling |
| **$20^\circ$** | $1.0111$ | $0.5151$ | **$1.96$** | $1.0584$ | $0.5511$ | $1.92$ ($-2.2\%$) | `2 kHz @ x/c=0.05` | $0.3685 \to 0.3819$ | Extreme bluff-body stall ($+5.6\%\ \overline{C_L}$ at `1 kHz`) |

### Key Physical Findings (`N = 18`)
1. **Optimal Control Envelope ($12^\circ \le \alpha \le 16^\circ$):** Leading-edge plasma actuation (`1 kHz @ x/c = 0.03`) cuts pressure drag by **50.8%–65.2%**, suppresses unsteady vortex shedding (`std_cl`) by **82.5%–94.9%**, and increases aerodynamic efficiency ($\overline{C_L}/\overline{C_D}$) by **+54.6% to +99.5%**.
2. **Leading-Edge Placement Advantage:** Across all controllable post-stall angles ($12^\circ$–$16^\circ$), injecting momentum near the suction peak (`x/c = 0.03`, `1 kHz`) consistently outperforms downstream placement (`x/c = 0.05`, `2 kHz`).
3. **Momentum Authority Boundary ($\alpha \ge 18^\circ$):** Beyond $16^\circ$, the leading-edge adverse pressure gradient exceeds steady $15\text{ kV}$ wall-jet momentum authority, defining a clear physical operating boundary for Phase 3 PINN control optimization.

### Surrogate Aerodynamic Polars (Live Continuous Pipeline Output)

![Phase 2 Surrogate Aerodynamic Polars](phase2_re100k_sweep/surrogate_artifacts/surrogate_aerodynamic_polars.png)

![Phase 2 Surrogate Aerodynamic Polars Zoomed](phase2_re100k_sweep/surrogate_artifacts/surrogate_aerodynamic_polars_zoomed.png)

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

- `generate_naca0015.py` — Generates NACA 0015 airfoil surface geometry for $c = 0.10\text{ m}$.
- `mesh/build_cgrid_2d.py` — Builds the $36,500$-cell structured C-grid (`y+ < 1.0`).
- `validate_phase1_re100k.py` — Extracts converged $C_L$, $C_D$, $L/D$, and $y^+$ metrics, producing `phase1_re100k_validation_polar.png`.
- `analyze_phase1_re100k_metrics.py` — Computes $\alpha_{\text{stall}}$, $C_{L,\max}$, and pre-stall / full-sweep Mean Absolute Percentage Error (MAPE) against NeuralFoil in `results/phase1_re100k_error_summary.csv`.

---

### Phase 2: Transient DBD Plasma Actuation Sweep
Simulates unsteady flow separation and plasma-assisted reattachment in `phase2_re100k_sweep/` using `pimpleFoam` with the **Shyy / Jayaraman** phenomenological body-force model via OpenFOAM `fvOptions`:

$$E_0 = \frac{V_{\text{app}}}{d_{\text{gap}}}, \qquad \mathbf{f}_b = \alpha_{\text{coll}}\, \rho_c\, e\, \mathbf{E}(x,y)\,\delta(E > E_b)$$

with dielectric gap $d_{\text{gap}} = 2.0\text{ mm}$, breakdown threshold $E_b = 3.0 \times 10^6\text{ V/m}$ ($V_b = 3.0\text{ kV}$), discharge region $b = 5.0\text{ mm} \times a = 1.5\text{ mm}$, charge density $n_c = 10^{17}\text{ m}^{-3}$, and momentum coefficient:

$$C_\mu = \frac{F'_{b,\text{span}}}{\frac{1}{2}\rho U_\infty^2 c}$$

- **Sweep Design (52 High-Authority Active Target Cases from 90-Case Grid):**
  - **6 Transient Baselines:** $\alpha \in \{10^\circ, 12^\circ, 14^\circ, 16^\circ, 18^\circ, 20^\circ\}$ at $V_{\text{app}} = 0\text{ kV}$.
  - **46 Active Plasma Cases:** High-authority voltage levels ($11, 13, 15\text{ kV}$ across post-stall $\alpha \in [12^\circ, 20^\circ]$ plus attached $10^\circ$ anchors), frequency $f \in \{1000, 2000, 3000\}\text{ Hz}$, and placement $x/c \in \{0.03, 0.05, 0.10\}$ (low-authority $7\text{ kV}$ / $9\text{ kV}$ sub-threshold runs pruned for compute efficiency).
- **Scripts:**
  - `generate_phase2_plasma_sweep.py` — Builds all 90 case directories, `fvOptions` force fields, `manifest.json`, and `phase2_re100k_sweep/run_sweep.sh`.
  - `extract_phase2_re100k_dataset.py` — Computes analytical $C_\mu$ and baseline-paired gains ($\Delta C_L, \Delta C_D, \Delta(L/D)$) into `results/phase2_re100k_ml_dataset.csv`.

---

### Phase 3: PINN & Surrogate Modeling
Trains and evaluates multi-output surrogates predicting $(C_L, C_D)$ from $(\alpha, V_{\text{app}}, f, x/c, C_\mu)$ via 5-fold cross-validation (`train_phase3_pinn_surrogate.py`):

- **Gaussian Process Regressor (GPR):** Matérn-$5/2$ + `WhiteKernel` (`scikit-learn`).
- **Multi-Layer Perceptron (MLP):** Feedforward `tanh` baseline (`scikit-learn`).
- **`AeroPlasmaPINN` (`PyTorch`):** Residual baseline + plasma-increment network with automatic differentiation (`torch.autograd.grad`) enforcing zero actuation below breakdown ($V_{\text{app}} \le 3.0\text{ kV}$), post-stall lift-gain monotonicity ($\partial C_L / \partial V_{\text{app}} \ge 0$ for $\alpha \ge 12^\circ, V_{\text{app}} > V_b$), and physical drag bounds.
- **Outputs (`results/phase3_surrogate_models/`):** `aero_plasma_pinn.pt`, `sklearn_surrogates.joblib`, `phase3_cv_metrics.json`, and `phase3_pinn_surrogate_response.png`.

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
├── phase2_re100k_sweep/                 # Active URANS sweep, modeling dataset & polar plots
└── results/
    ├── neuralfoil_ref_re100k.csv        # NeuralFoil reference polars (Ncrit = 9 & 4.3)
    ├── phase1_re100k_error_summary.csv  # Phase 1 CFD vs. NeuralFoil error table
    ├── phase2_re100k_ml_dataset.csv     # Phase 2 extracted CFD + C_mu dataset
    ├── phase4_wind_tunnel_template.csv  # Phase 4 30-run wind-tunnel log template
    └── phase3_surrogate_models/         # Saved PINN, GPR/MLP models & CV metrics

- `train_surrogate.py` & `predict_surrogate.py` — Trains a heteroscedastic PyTorch ensemble with 90% split-conformal calibration (`conformal_q90`) and ranks 816 design points by uncertainty-penalized Lower Confidence Bound (LCB).
- `plot_surrogate_polars.py` — Generates full-range and zoomed aerodynamic polar + uncertainty figures (`surrogate_artifacts/surrogate_aerodynamic_polars*.png` and `.pdf`).
- `run_phase2_pipeline.sh` — Orchestrates dataset ingestion, surrogate retraining, polar figure rendering, and conditional commits/pushes to `cgrid-baseline` every 30 minutes.
