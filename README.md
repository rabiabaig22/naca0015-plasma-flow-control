# NACA 0015 Active Flow Control via DBD Plasma Actuators ($Re = 100,000$)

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
