
```markdown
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

<p align="center">
  <img src="results/spatial_fields/cgrid_mesh_and_actuator_zoom.png" alt="Zoomed-in view of the 36,500-cell structured C-grid mesh around the NACA 0015 airfoil and DBD plasma actuator location at x/c = 0.058" width="92%" />
</p>

*Left:* Near-airfoil structured C-grid cell distribution around the NACA 0015 profile ($c = 0.10\text{ m}$). *Right:* Leading-edge zoom highlighting the optimized DBD plasma actuator placement at $x/c = 0.058$ ($\alpha = 16^\circ$).

### Steady Baseline Validation Polar

<p align="center">
  <img src="results/phase1_re100k_validation_polar.png" alt="Phase 1 NACA 0015 Steady Baseline Validation Polar against NeuralFoil" width="88%" />
</p>

*Comparison of steady OpenFOAM `simpleFoam` ($k\text{-}\omega\text{ SST}$) lift and drag polars against NeuralFoil reference curves ($N_{\text{crit}} = 9.0$ and $4.3$) across $\alpha \in [0^\circ, 20^\circ]$.*

---

## Phase 2: Unsteady DBD Plasma Sweep & Closed-Loop Verification

### 1. Closed-Loop CFD Verification (`plasma_opt_a16_gpr`, $\alpha = 16^\circ$)

Continuous optimization over the trained surrogate proposed a novel operating point ($V = 10.89\text{ kV}$, $f = 1539.9\text{ Hz}$, $x/c = 0.058$), which was executed in OpenFOAM `pimpleFoam` to verify surrogate predictions against CFD ground truth:

| Case | $V$ (kV) | $f$ (Hz) | $x/c$ | $\overline{C_L}$ ($\pm$ std) | $\overline{C_D}$ ($\pm$ std) | $L/D$ | vs. Baseline $L/D$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_a16_v00` | 0.00 | 0 | — | 0.9067 ± 0.4502 | 0.3517 ± 0.1550 | 2.58 | — |
| `plasma_a16_v11_f2k_x10` (Sweep Best) | 11.00 | 2000 | 0.100 | 0.6870 ± 0.0236 | 0.1420 ± 0.0072 | 4.84 | +87.7% |
| `plasma_opt_a16_gpr` (CFD Actual) | 10.89 | 1540 | 0.058 | 0.7091 ± 0.0367 | 0.1494 ± 0.0114 | 4.75 | +84.1% |
| `plasma_opt_a16_gpr` (GPR Pred) | 10.89 | 1540 | 0.058 | 0.6480 ± 0.183 | 0.1089 | 5.95 | +130.6% |

* **vs. Baseline:** `+84.1%` $L/D$, `-57.5%` drag, and `-91.8%` lift buffeting (`std_cl`).
* **vs. Discrete Sweep Best:** Within `-1.9%` $L/D$ at slightly lower applied voltage (`10.89 kV` vs. `11.00 kV`).
* **Uncertainty Calibration:** Actual $C_L$ (`0.7091`) landed well inside the GPR predicted uncertainty band (`0.6480 ± 0.183`).

### 2. Phase 2 11 kV Aerodynamic Performance Heatmaps ($\alpha = 12^\circ\text{--}18^\circ$)

<p align="center">
  <img src="results/phase2_11kv_ld_heatmaps_12_18deg.png" alt="Phase 2 11 kV L/D Heatmaps across angle of attack, frequency, and actuator chordwise location" width="90%" />
</p>

*Lift-to-drag ratio ($L/D$) sensitivity across driving frequency ($f$) and chordwise actuator position ($x/c$) at $V = 11\text{ kV}$ in the post-stall regime ($\alpha = 12^\circ\text{--}18^\circ$).*

### 3. Spatial Flow Field Contours (`plasma_opt_a16_gpr`, $t = 0.25\text{ s}$)

All `36,500` reconstructed cell centers and flow fields `(x, y, u, v, p)` from `plasma_opt_a16_gpr/0.25` were exported to `results/spatial_fields/plasma_opt_a16_gpr_t025_fields.csv`.

<p align="center">
  <img src="results/spatial_fields/plasma_opt_a16_gpr_t025_contours.png" alt="NACA 0015 plasma_opt_a16_gpr Velocity Magnitude and Kinematic Pressure Contours at t = 0.25 s" width="92%" />
</p>

*300 DPI thesis figure showing velocity magnitude $|U|$ and kinematic pressure $p/\rho$ at $t = 0.25\text{ s}$ with the masked NACA 0015 profile and DBD actuator location ($x/c = 0.058$) highlighted. Coherent low-pressure vortex cores align 1-for-1 with high-velocity pockets along the suction surface, confirming energized shear-layer attachment.*

---

## Phase 3: Surrogate Modeling, Active Learning & Spatial PINN Ablation

### 1. Active-Learning Surrogate Benchmark (5-Fold CV, $N = 52 \to 53$)

Appending `plasma_opt_a16_gpr` back into `results/phase2_re100k_ml_dataset.csv` improved drag prediction across all three models and pushed `GPR_Matern52` past $C_D$ $R^2 = 0.70$:

| Model | $C_L$ RMSE ($52 \to 53$) | $C_L$ $R^2$ ($52 \to 53$) | $C_D$ RMSE ($52 \to 53$) | $C_D$ $R^2$ ($52 \to 53$) |
| :--- | :---: | :---: | :---: | :---: |
| `GPR_Matern52` | 0.1408 → 0.1390 | 0.5273 → 0.5332 | 0.08536 → 0.08042 | 0.6742 → 0.7078 |
| `Sklearn_MLP` | 0.1841 → 0.1694 | 0.1915 → 0.3060 | 0.10171 → 0.09409 | 0.5374 → 0.6000 |
| `PyTorch_AeroPlasmaPINN` | 0.1411 → 0.1486 | 0.5255 → 0.4664 | 0.10308 → 0.10098 | 0.5249 → 0.5392 |

* **Fitted `GPR_Matern52` kernel:** `1.2**2 * Matern(length_scale=[1.22, 5.51, 2.03, 1.65, 3.78], nu=2.5) + WhiteKernel(noise_level=0.0657)` — all five input features actively contribute to the fit with well-behaved noise convergence.

### 2. Spatial Field PINN Ablation (`TSA-PINN` vs. Standard `tanh`)

Matched-budget ablation evaluated on the exact same `14,969` train / `3,743` held-out test cell split from the near-airfoil domain (`600` epochs, CPU, continuity residual $\nabla \cdot \mathbf{u} = 0$):

| Field | `tanh` Baseline RMSE | `TSA-PINN` RMSE | `tanh` $R^2$ | `TSA-PINN` $R^2$ | $\Delta R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $u$ (m/s) | 3.7078 | 3.2685 (-11.8%) | 0.7326 | 0.7922 | +0.0596 |
| $v$ (m/s) | 2.6005 | 2.4339 (-6.4%) | 0.6954 | 0.7332 | +0.0378 |
| $p/\rho$ (m²/s²) | 26.5086 | 26.3093 (-0.8%) | 0.8761 | 0.8779 | +0.0018 |

* **Inference Speed:** `0.98 ms` (`TSA-PINN`) vs. `1.61 ms` (`tanh`) for all `3,743` held-out test cells (`28.15 s` vs. `18.59 s` CPU training time).
* **Physical Takeaway:** Trainable sinusoidal activations ($\sin(\omega x)$) directly mitigate spectral bias on the sharp, oscillatory velocity gradients in the plasma-induced vortex train.

### 3. Converged Deep `TSA-PINN` (`5×64`, 5,000 Epochs, StepLR + Slope Recovery)

* **Device / Runtime:** `cpu` (`322.60 s` training, `3.17 ms` inference for `3,743` test cells); checkpoint saved to `results/spatial_fields/tsa_pinn_gpu_checkpoints/tsa_pinn_ep5000.pt`.
* **Held-out metrics:**
  * **$u$ (m/s):** `RMSE = 2.4837`, $R^2 = 0.8800$ (`+0.0878` vs. 600-ep TSA-PINN; `+0.1474` vs. `tanh`)
  * **$v$ (m/s):** `RMSE = 1.9164`, $R^2 = 0.8346$ (`+0.1014` vs. 600-ep TSA-PINN; `+0.1392` vs. `tanh`)
  * **$p/\rho$ (m²/s²):** `RMSE = 19.3942`, $R^2 = 0.9337$ (`+0.0558` vs. 600-ep TSA-PINN; `+0.0576` vs. `tanh`)

---

## Phase 4: Wind-Tunnel Validation Pipeline (Staged)

The 30-run experimental validation matrix (`results/phase4_wind_tunnel_template.csv`) and comparison script (`compare_phase4_wind_tunnel.py`) are verified end-to-end and ready for lab measurements:

* **Block A (`WT-A01..A10`):** Unactuated baseline polar ($\alpha = 0^\circ\text{--}20^\circ$, $V = 0\text{ kV}$).
* **Block B (`WT-B01..B06`):** Post-stall voltage sweep (`7, 11, 15 kV` + `plasma_opt_a16_gpr` anchor).
* **Blocks C–E (`WT-C01..E06`):** Actuator placement ($x/c = 0.03, 0.05, 0.10$), frequency (`1–3 kHz`), and deep-stall recovery ($\alpha = 16^\circ, 18^\circ, 20^\circ$).
* **Diagnostics & Safety:** $Q\text{--}V$ Lissajous power measurement (series monitor capacitor in X–Y mode), Pitot-static + `MPXV7002DP` + Arduino traverses, `0.32 mm` Nichrome smoke-wire with `532 nm` laser sheet, and 13 mandatory HV/$\text{O}_3$ safety controls.

Once lab data is logged, run:

```bash
python compare_phase4_wind_tunnel.py
```

This updates `results/phase4_validation_comparison.csv` and generates `results/phase4_cfd_pinn_vs_experiment.png`.

---

## Physical & Numerical Specifications ($Re = 100,000$)

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| Airfoil Profile | NACA 0015 (sharp TE) | Generated via `generate_naca0015.py` |
| Chord Length ($c$) | $0.10\text{ m}$ ($100\text{ mm}$) | Span extrusion $\Delta z = 0.01\text{ m}$, $A_{\text{ref}} = 0.001\text{ m}^2$ |
| Freestream Velocity ($U_\infty$) | $15.0\text{ m/s}$ | Kinematic viscosity $\nu = 1.5 \times 10^{-5}\text{ m}^2/\text{s}$ |
| Reynolds Number ($Re$) | $100,000$ | Transitional / post-stall separation regime |
| Computational Grid | Structured 2D C-Grid | `mesh/build_cgrid_2d.py` (`36,500` hexahedra, `20c` vertical, `25c` wake) |
| Wall Resolution ($y^+$) | $y^+ < 1.0$ | First-cell height $\Delta y_1 = 2.0 \times 10^{-5}\text{ m}$, growth ratio `1.12` |
| Phase 1 Turbulence Model | $k\text{-}\omega\text{ SST}$ | Steady `simpleFoam` (`2000` iterations, trailing `500`-iteration average) |
| Phase 2 Transient Solver | `pimpleFoam` + `fvOptions` | Unsteady baseline and active DBD plasma cases across 8 MPI cores |

---

## Repository Structure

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
├── plot_mesh_and_actuator.py            # 300 DPI C-grid mesh & actuator zoom plotter
├── compare_phase4_wind_tunnel.py        # Phase 4 30-run wind-tunnel comparison script
├── phase2_re100k_sweep/                 # Active URANS sweep, modeling dataset & polar plots
└── results/
    ├── neuralfoil_ref_re100k.csv        # NeuralFoil reference polars (Ncrit = 9 & 4.3)
    ├── phase1_re100k_error_summary.csv  # Phase 1 CFD vs. NeuralFoil error table
    ├── phase1_re100k_validation_polar.png
    ├── phase2_re100k_ml_dataset.csv     # Phase 2/3 extracted CFD + C_mu dataset (N = 53)
    ├── phase2_11kv_ld_heatmaps_12_18deg.png
    ├── phase4_wind_tunnel_template.csv  # Phase 4 30-run wind-tunnel log template
    ├── phase3_surrogate_models/         # Saved PINN, GPR/MLP models, CV metrics & plots
    └── spatial_fields/                  # 36,500-cell CSV export, checkpoint, mesh zoom & 300 DPI contours
```
```

*(Quick note: if `phase1_re100k_validation_polar.png` or any of the Phase 2/3 plot filenames inside `results/phase3_surrogate_models/` have slightly different names on disk, check them with `ls results/*.png results/phase3_surrogate_models/*.png results/spatial_fields/*.png` before pushing so every image renders cleanly on GitHub.)*
