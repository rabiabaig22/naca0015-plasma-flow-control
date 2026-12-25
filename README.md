# NACA 0015 Active Flow Control via DBD Plasma Actuation ($Re = 100,000$)

Computational Fluid Dynamics (CFD), Physics-Informed Neural Network (PINN) surrogate modeling, and wind-tunnel validation pipeline for Dielectric Barrier Discharge (DBD) plasma stall control on a NACA 0015 airfoil ($c = 0.10\text{ m}$, $Re = 100,000$) using OpenFOAM (v2412), Gmsh, Python, scikit-learn, and PyTorch.

---

## Project Status (Phases 1–3 Complete & Verified; Phase 4 Staged)

* **Phase 1 — Completed & Validated:** Steady $k\text{-}\omega\text{ SST}$ baseline polar ($\alpha \in [0^\circ, 20^\circ]$) validated against NeuralFoil ($N_{\text{crit}} = 9.0$ and $4.3$) on a `36,500`-cell structured C-grid ($y^+ < 1.0$).
* **Phase 2 — Complete ($N = 52$ Sweep + Closed-Loop Verification):** Completed all 52 high-authority unsteady `pimpleFoam` runs (`0` duplicates, `0` NaNs, `0` outliers, $t_{\text{end}} = 0.25\text{ s}$) plus the closed-loop optimizer verification run `plasma_opt_a16_gpr` ($N = 53$ total).
* **Phase 3 — Complete (Surrogates, Active Learning & Spatial PINN Ablation):** Updated 5-fold CV scalar surrogates (`GPR_Matern52`, `Sklearn_MLP`, `AeroPlasmaPINN`) at $N = 53$, exported all `36,500` cell fields from `plasma_opt_a16_gpr/0.25`, generated the 300 DPI thesis contour and C-grid mesh zoom figures, and completed both the matched-budget `TSA-PINN` vs. `tanh` ablation and the converged `5×64` `DeepTSAPINN` run.
* **Phase 4 — Staged & Software Verified:** 30-run wind-tunnel validation template (`results/phase4_wind_tunnel_template.csv`) and comparison pipeline (`compare_phase4_wind_tunnel.py`) verified end-to-end via dry run and ready for physical lab data.

---

## Phase 1: Steady Baseline Validation ($\alpha \in [0^\circ, 20^\circ]$)

Unactuated steady `simpleFoam` ($k\text{-}\omega\text{ SST}$) aerodynamic polar validated against NeuralFoil ($N_{\text{crit}} = 9.0$ and $4.3$) on the `36,500`-cell structured C-grid ($y^+ < 1.0$).

### C-Grid Mesh & DBD Plasma Actuator Geometry
![C-Grid Mesh and DBD Plasma Actuator Zoom](results/spatial_fields/cgrid_mesh_and_actuator_zoom.png)

### Steady Baseline Validation Polar
![Phase 1 NACA 0015 Steady Baseline Validation Polar](phase1_re100k_validation_polar.png)

---

## Phase 2: Unsteady DBD Plasma Sweep & Closed-Loop Verification

### 1. Closed-Loop CFD Verification (`plasma_opt_a16_gpr`, $\alpha = 16^\circ$)

| Case | $V$ (kV) | $f$ (Hz) | $x/c$ | $\overline{C_L}$ ($\pm$ std) | $\overline{C_D}$ ($\pm$ std) | $L/D$ | vs. Baseline $L/D$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_a16_v00` | 0.00 | 0 | — | 0.9067 ± 0.4502 | 0.3517 ± 0.1550 | 2.58 | — |
| `plasma_a16_v11_f2k_x10` (Sweep Best) | 11.00 | 2000 | 0.100 | 0.6870 ± 0.0236 | 0.1420 ± 0.0072 | 4.84 | +87.7% |
| `plasma_opt_a16_gpr` (CFD Actual) | 10.89 | 1540 | 0.058 | 0.7091 ± 0.0367 | 0.1494 ± 0.0114 | 4.75 | +84.1% |
| `plasma_opt_a16_gpr` (GPR Pred) | 10.89 | 1540 | 0.058 | 0.6480 ± 0.183 | 0.1089 | 5.95 | +130.6% |

### 2. Surrogate Polars & 11 kV Heatmaps
![Phase 2 Surrogate Aerodynamic Polars](phase2_re100k_sweep/surrogate_artifacts/surrogate_aerodynamic_polars.png)
![Phase 2 Surrogate Aerodynamic Polars Zoomed](phase2_re100k_sweep/surrogate_artifacts/surrogate_aerodynamic_polars_zoomed.png)
![Phase 2 11 kV L/D Heatmaps](results/phase2_11kv_ld_heatmaps_12_18deg.png)

### 3. Spatial Flow Field Contours (`plasma_opt_a16_gpr`, $t = 0.25\text{ s}$)
![NACA 0015 plasma_opt_a16_gpr Velocity and Pressure Contours](results/spatial_fields/plasma_opt_a16_gpr_t025_contours_thesis.png)

---

## Phase 3: Surrogate Modeling, Active Learning & Spatial PINN Ablation

### 1. Active-Learning Surrogate Benchmark (5-Fold CV, $N = 52 \to 53$)

| Model | $C_L$ RMSE ($52 \to 53$) | $C_L$ $R^2$ ($52 \to 53$) | $C_D$ RMSE ($52 \to 53$) | $C_D$ $R^2$ ($52 \to 53$) |
| :--- | :---: | :---: | :---: | :---: |
| `GPR_Matern52` | 0.1408 → 0.1390 | 0.5273 → 0.5332 | 0.08536 → 0.08042 | 0.6742 → 0.7078 |
| `Sklearn_MLP` | 0.1841 → 0.1694 | 0.1915 → 0.3060 | 0.10171 → 0.09409 | 0.5374 → 0.6000 |
| `PyTorch_AeroPlasmaPINN` | 0.1411 → 0.1486 | 0.5255 → 0.4664 | 0.10308 → 0.10098 | 0.5249 → 0.5392 |

### 2. Surrogate Response & $\alpha = 16^\circ$ Optimization Surface
![Phase 3 PINN and Surrogate Response](results/phase3_surrogate_models/phase3_pinn_surrogate_response.png)
![Optimal Plasma Surface at AoA 16 deg](results/phase3_surrogate_models/optimal_plasma_surface_a16.png)

### 3. Spatial Field PINN Ablation (`TSA-PINN` vs. Standard `tanh`)

| Field | `tanh` Baseline RMSE | `TSA-PINN` RMSE | `tanh` $R^2$ | `TSA-PINN` $R^2$ | $\Delta R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $u$ (m/s) | 3.7078 | 3.2685 (-11.8%) | 0.7326 | 0.7922 | +0.0596 |
| $v$ (m/s) | 2.6005 | 2.4339 (-6.4%) | 0.6954 | 0.7332 | +0.0378 |
| $p/\rho$ (m²/s²) | 26.5086 | 26.3093 (-0.8%) | 0.8761 | 0.8779 | +0.0018 |

* **Converged Deep `TSA-PINN` (`5×64`, 5,000 Epochs):**
  * **$u$ (m/s):** `RMSE = 2.4837`, $R^2 = 0.8800$
  * **$v$ (m/s):** `RMSE = 1.9164`, $R^2 = 0.8346$
  * **$p/\rho$ (m²/s²):** `RMSE = 19.3942`, $R^2 = 0.9337$

---

## Phase 4: Wind-Tunnel Validation Pipeline (Staged)

Run `python compare_phase4_wind_tunnel.py` after logging lab measurements into `results/phase4_wind_tunnel_template.csv` to update `results/phase4_validation_comparison.csv` and render `results/phase4_cfd_pinn_vs_experiment.png`.
