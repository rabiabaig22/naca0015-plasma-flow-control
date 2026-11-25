# NACA 0015 Plasma Actuator Aerodynamics (OpenFOAM Phase 1 & Phase 2)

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
