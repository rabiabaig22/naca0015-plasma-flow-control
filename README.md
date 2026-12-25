# NACA 0015 Active Flow Control via DBD Plasma Actuation ($Re = 100{,}000$)

Computational Fluid Dynamics (CFD), Physics-Informed Neural Network (PINN) surrogate modeling, and wind-tunnel validation pipeline for Dielectric Barrier Discharge (DBD) plasma stall control on a **NACA 0015** airfoil ($c = 0.10\text{ m}$, $Re = 100{,}000$) using **OpenFOAM (v2412)**, **Gmsh**, **Python**, **scikit-learn**, and **PyTorch**.

---

## Project Status (Phases 1–3 Complete & Verified; Phase 4 Staged)

- **Phase 1 — Completed & Validated:** Steady $k\text{-}\omega\text{ SST}$ baseline polar ($\alpha \in [0^\circ, 20^\circ]$) validated against **NeuralFoil** ($N_{\text{crit}} = 9.0$ and $4.3$) on a $36{,}500$-cell structured C-grid ($y^+ < 1.0$).
- **Phase 2 — Complete (`N = 52` Sweep + Closed-Loop Verification):** Completed all 52 high-authority unsteady `pimpleFoam` runs (`0` duplicates, `0` NaNs, `0` outliers, $t_{\text{end}} = 0.25\text{ s}$) plus the closed-loop optimizer verification run **`plasma_opt_a16_gpr`** ($N = 53$ total).
- **Phase 3 — Complete (Surrogates, Active Learning & Spatial PINN Ablation):** Updated 5-fold CV scalar surrogates (`GPR_Matern52`, `Sklearn_MLP`, `AeroPlasmaPINN`) at `N = 53`, exported all `36,500` cell fields from `plasma_opt_a16_gpr/0.25`, generated the 300 DPI thesis contour figure, and completed the matched-budget **`TSA-PINN` vs. `tanh`** spatial field ablation.
- **Phase 4 — Staged:** 30-run wind-tunnel validation template (`results/phase4_wind_tunnel_template.csv`) and comparison script (`compare_phase4_wind_tunnel.py`) ready for lab data.

---

## Phase 1: Steady Baseline Validation ($\alpha \in [0^\circ, 20^\circ]$)

Unactuated steady `simpleFoam` ($k\text{-}\omega\text{ SST}$) aerodynamic polar validated against **NeuralFoil** ($N_{\text{crit}} = 9.0$ and $4.3$) on the $36{,}500$-cell structured C-grid ($y^+ < 1.0$).

![Phase 1 NACA 0015 Steady Baseline Validation Polar](phase1_re100k_validation_polar.png)

---

## Phase 2 & 3 Highlight Results

### 1. Closed-Loop CFD Verification (`plasma_opt_a16_gpr`, $\alpha = 16^\circ$)
Continuous optimization over the trained surrogate proposed a novel operating point ($V = 10.89\text{ kV}$, $f = 1539.9\text{ Hz}$, $x/c = 0.058$), which was executed in OpenFOAM `pimpleFoam` to verify surrogate predictions against CFD ground truth:

| Case | $V$ (kV) | $f$ (Hz) | $x/c$ | $\overline{C_L}$ ($\pm$ std) | $\overline{C_D}$ ($\pm$ std) | $L/D$ | vs. Baseline $L/D$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_a16_v00` | `0.00` | `0` | — | `0.9067 ± 0.4502` | `0.3517 ± 0.1550` | `2.58` | — |
| `plasma_a16_v11_f2k_x10` (Sweep Best) | `11.00` | `2000` | `0.100` | `0.6870 ± 0.0236` | `0.1420 ± 0.0072` | **`4.84`** | `+87.7%` |
| **`plasma_opt_a16_gpr` (CFD Actual)** | **`10.89`** | **`1540`** | **`0.058`** | **`0.7091 ± 0.0367`** | **`0.1494 ± 0.0114`** | **`4.75`** | **`+84.1%`** |
| `plasma_opt_a16_gpr` (GPR Pred) | `10.89` | `1540` | `0.058` | `0.6480 ± 0.183` | `0.1089` | `5.95` | `+130.6%` |

- **vs. Baseline:** **`+84.1%`** $L/D$, **`-57.5%`** drag, and **`-91.8%`** lift buffeting (`std_cl`).
- **vs. Discrete Sweep Best:** Within **`-1.9%`** $L/D$ at slightly lower applied voltage (`10.89 kV` vs. `11.00 kV`).
- **Uncertainty Calibration:** Actual $C_L$ (`0.7091`) landed well inside the GPR predicted uncertainty band (`0.6480 ± 0.183`).

#### Phase 2 Surrogate Aerodynamic Polars
![Phase 2 Surrogate Aerodynamic Polars](phase2_re100k_sweep/surrogate_artifacts/surrogate_aerodynamic_polars.png)

![Phase 2 Surrogate Aerodynamic Polars Zoomed](phase2_re100k_sweep/surrogate_artifacts/surrogate_aerodynamic_polars_zoomed.png)

---

### 2. Active-Learning Surrogate Benchmark (5-Fold CV, `N = 52 → 53`)
Appending `plasma_opt_a16_gpr` back into `results/phase2_re100k_ml_dataset.csv` improved drag prediction across all three models and pushed **`GPR_Matern52`** past $C_D\ R^2 = 0.70$:

| Model | $C_L$ RMSE (`52 → 53`) | $C_L$ $R^2$ (`52 → 53`) | $C_D$ RMSE (`52 → 53`) | $C_D$ $R^2$ (`52 → 53`) |
| :--- | :---: | :---: | :---: | :---: |
| **`GPR_Matern52`** | `0.1408` → **`0.1390`** | `0.5273` → **`0.5332`** | `0.08536` → **`0.08042`** | `0.6742` → **`0.7078`** |
| `Sklearn_MLP` | `0.1841` → **`0.1694`** | `0.1915` → **`0.3060`** | `0.10171` → **`0.09409`** | `0.5374` → **`0.6000`** |
| `PyTorch_AeroPlasmaPINN` | `0.1411` → `0.1486` | `0.5255` → `0.4664` | `0.10308` → **`0.10098`** | `0.5249` → **`0.5392`** |

- **Fitted `GPR_Matern52` kernel:** `1.2**2 * Matern(length_scale=[1.22, 5.51, 2.03, 1.65, 3.78], nu=2.5) + WhiteKernel(noise_level=0.0657)` — all five input features actively contribute to the fit with well-behaved noise convergence.

#### Surrogate Response Curves & $\alpha = 16^\circ$ Optimization Surface
![Phase 3 PINN & Surrogate Response](results/phase3_surrogate_models/phase3_pinn_surrogate_response.png)

![Optimal Plasma Surface at AoA 16 deg](results/phase3_surrogate_models/optimal_plasma_surface_a16.png)

---

### 3. Spatial Field Extraction & Contour Visualization
All `36,500` reconstructed cell centers and flow fields `(x, y, u, v, p)` from `plasma_opt_a16_gpr/0.25` were exported to `results/spatial_fields/plasma_opt_a16_gpr_t025_fields.csv`.

![NACA 0015 plasma_opt_a16_gpr Velocity and Pressure Contours](results/spatial_fields/plasma_opt_a16_gpr_t025_contours_thesis.png)

*300 DPI thesis figure showing velocity magnitude $\vert{}U\vert{}$ and kinematic pressure $p/\rho$ at $t = 0.25\text{ s}$ with the masked NACA 0015 profile and DBD actuator location ($x/c = 0.058$) highlighted. Coherent low-pressure vortex cores align 1-for-1 with high-velocity pockets along the suction surface, confirming energized shear-layer attachment.*

---

### 4. Spatial Field PINN Ablation (`TSA-PINN` vs. Standard `tanh`)
Matched-budget ablation evaluated on the exact same `14,969` train / `3,743` held-out test cell split from the near-airfoil domain (`600` epochs, CPU, continuity residual $\nabla \cdot \mathbf{u} = 0$):

| Field | `tanh` Baseline RMSE | **TSA-PINN RMSE** | `tanh` $R^2$ | **TSA-PINN $R^2$** | $\Delta R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **$u$ (m/s)** | `3.7078` | **`3.2685`** (`-11.8%`) | `0.7326` | **`0.7922`** | **`+0.0596`** |
| **$v$ (m/s)** | `2.6005` | **`2.4339`** (`-6.4%`) | `0.6954` | **`0.7332`** | **`+0.0378`** |
| **$p/\rho$ (m²/s²)** | `26.5086` | **`26.3093`** (`-0.8%`) | `0.8761` | **`0.8779`** | **`+0.0018`** |

- **Inference Speed:** **`0.98 ms`** (`TSA-PINN`) vs. `1.61 ms` (`tanh`) for all `3,743` held-out test cells (`28.15 s` vs. `18.59 s` CPU training time).
- **Physical Takeaway:** Trainable sinusoidal activations ($\sin(\omega x)$) directly mitigate spectral bias on the sharp, oscillatory velocity gradients in the plasma-induced vortex train.

---

## 1. Physical & Numerical Specifications ($Re = 100{,}000$)

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| **Airfoil Profile** | NACA 0015 (sharp TE) | Generated via `generate_naca0015.py` |
| **Chord Length ($c$)** | $0.10\text{ m}$ ($100\text{ mm}$) | Span extrusion $\Delta z = 0.01\text{ m}$, $A_{\text{ref}} = 0.001\text{ m}^2$ |
| **Freestream Velocity ($U_\infty$)** | $15.0\text{ m/s}$ | Kinematic viscosity $\nu = 1.5 \times 10^{-5}\text{ m}^2/\text{s}$ |
| **Reynolds Number ($Re$)** | $100{,}000$ | Transitional / post-stall separation regime |
| **Computational Grid** | Structured 2D C-Grid | `mesh/build_cgrid_2d.py` ($36{,}500$ hexahedra, $20c$ vertical, $25c$ wake) |
| **Wall Resolution ($y^+$)** | $y^+ < 1.0$ | First-cell height $\Delta y_1 = 2.0 \times 10^{-5}\text{ m}$, growth ratio $1.12$ |
| **Phase 1 Turbulence Model** | $k\text{-}\omega\text{ SST}$ | Steady `simpleFoam` (`2000` iterations, trailing `500`-iteration average) |
| **Phase 2 Transient Solver** | `pimpleFoam` + `fvOptions` | Unsteady baseline and active DBD plasma cases across 8 MPI cores |

---

## 2. Four-Phase Execution Pipeline

- **Phase 1 — Steady Baseline Validation:** `generate_naca0015.py`, `mesh/build_cgrid_2d.py`, `validate_phase1_re100k.py`, and `analyze_phase1_re100k_metrics.py` establish the unactuated polar ($\alpha \in [0^\circ, 20^\circ]$) against NeuralFoil ($N_{\text{crit}} = 9.0$ and $4.3$).
- **Phase 2 — Transient DBD Plasma Sweep:** `generate_phase2_plasma_sweep.py` and `extract_phase2_re100k_dataset.py` simulate unsteady flow separation with the Shyy/Jayaraman phenomenological body-force model ($d_{\text{gap}} = 2.0\text{ mm}$, $V_b = 3.0\text{ kV}$, $b = 5.0\text{ mm}$, $a = 1.5\text{ mm}$, $n_c = 10^{17}\text{ m}^{-3}$) across 6 unactuated baselines and 46 high-authority active plasma cases (`11, 13, 15 kV`; `1, 2, 3 kHz`; `x/c = 0.03, 0.05, 0.10`), plus the closed-loop `plasma_opt_a16_gpr` verification run (`N = 53`).
- **Phase 3 — Surrogate & PINN Modeling:** `train_phase3_pinn_surrogate.py` trains `GPR_Matern52`, `Sklearn_MLP`, and `AeroPlasmaPINN` (scalar physics-informed surrogate enforcing zero actuation below `3.0 kV` breakdown). Spatial `(x, y) -> (u, v, p)` fields from `plasma_opt_a16_gpr/0.25` are used to benchmark `TSA-PINN` vs. standard `tanh`.
- **Phase 4 — Wind-Tunnel Validation Matrix:** `results/phase4_wind_tunnel_template.csv` and `compare_phase4_wind_tunnel.py` define a 30-run experimental test protocol across five blocks (`WT-A01..E06`) for a `100 mm` NACA 0015 model with endplates at $Re = 100{,}000$.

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
    ├── phase2_re100k_ml_dataset.csv     # Phase 2/3 extracted CFD + C_mu dataset (N = 53)
    ├── phase4_wind_tunnel_template.csv  # Phase 4 30-run wind-tunnel log template
    ├── phase3_surrogate_models/         # Saved PINN, GPR/MLP models, CV metrics & plots
    └── spatial_fields/                  # 36,500-cell CSV export & 300 DPI thesis contours
