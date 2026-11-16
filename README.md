# NACA 0015 plasma flow control (FYP)

Final-year project: CFD study of a DBD plasma actuator on a NACA 0015 airfoil.

- **Phase 1 (current): no-plasma CFD baseline**, experimental validation outstanding.
- **Phase 2 (not started): plasma-actuator body-force model.**
- **Phase 3 (not started): baseline vs plasma comparison.**

> **Status: the baseline is NOT yet validated.** All aerodynamic values below are preliminary
> predictions of a steady, fully turbulent RANS model and have not been compared with experiment.

## Setup
Chord 0.15 m, U = 15 m/s, nu = 1.5e-5 m2/s (Re = 1.5e5), one-cell-thick 2D case (z = 0.002 m).
OpenFOAM v2412 (ESI), `simpleFoam`, k-omega SST, wall-resolved (low-Re wall functions).
Free-stream k and omega correspond to 0.5 % turbulence intensity and a viscosity ratio of 10;
these are assumed values, not taken from an experiment. Gmsh 4.14.

## Mesh (current): structured C-grid, hexahedral cells
`mesh/build_cgrid_2d.py` builds four structured blocks (upper C, lower C, two wake blocks).
The lower airfoil surface is the exact mirror of the upper one and the trailing edge is sharp.
- 34,500 hexahedra (baseline, `--refine 1.0`); first cell 2.9e-5 m, growth 1.15, 69 normal cells.
- Mirror symmetry check (`mesh/mirror_diag.py`): maximum mismatch 1e-8 m.
- Wall distance: y+ average 0.59 to 0.72, maximum 1.6 at 0 deg and about 2.8 at 13 to 16 deg.
- Variants: `--refine`, `--yfirst`, `--growth`, `--bump`, `--kaf`, `--kwake`, `--knorm`, and `--rfar` for independent mesh controls.

The first-generation mesh (unstructured prisms, 93,604 cells, no boundary layer, y+ 11 to 27) is in
`archive/first_generation/`. It gave Cl(0 deg) = -0.06 and a lift slope of 1.52 per rad, because
the mesh could not be mirror-symmetric and the top/bottom boundaries were symmetry planes.
It is kept for comparison only.

## Results so far (preliminary)
Lift symmetry check: Cl(0 deg) = 0.0000 (std 0.0006) and
Cl(+2) + Cl(-2) = -0.00001 on the C-grid.

**Mesh and scheme study**

- First-order upwind convection showed approximately 11 to 14 % Cd change per refinement step.
- Second-order schemes (`linearUpwind` for U, `limitedLinear` for k and omega) reduced mesh sensitivity, but did not establish mesh independence.
- An earlier second-order study found about 3.5 % Cd change between the 34,500 and 72,750 cell meshes.
- First-cell height sensitivity was relatively small in the tested cases, but surface point distribution remained important.

**Second airfoil-resolution and distribution study** (second-order schemes, 0 and 4 deg):

| Variant | Cells | Cd at 0 deg | Cd at 4 deg |
|---|---:|---:|---:|
| Baseline, 150 airfoil points | 34,500 | 0.01906 | 0.02096 |
| 300 airfoil points | 55,200 | 0.01810 | 0.02005 |
| 450 airfoil points | 75,900 | 0.01712 | 0.01901 |
| 600 airfoil points | 96,600 | 0.01681 | 0.01856 |
| Bump 0.06, 150 points | 34,500 | 0.01838 | 0.02014 |
| Bump 0.25, 150 points | 34,500 | 0.01998 | 0.02211 |

- From 450 to 600 airfoil points, Cd changed by a further 1.85 % at 0 deg and 2.32 % at 4 deg.
- Changing the bump parameter at fixed cell count changed Cd by approximately 3.5 to 5.5 %.
- At 4 deg, Cl increased from 0.3592 on the baseline mesh to 0.3698 on the 600-point mesh.
- Cl at 0 deg remained approximately zero across the tested variants.
- These results show diminishing changes with refinement, not mesh independence. The final 500-sample standard deviations have been calculated, but stationarity against preceding time windows still needs checking.

**Angle sweep, FIRST-ORDER schemes (superseded; to be rerun with second-order schemes):**

| alpha | Cl | Cd |
|---|---|---|
| 0 | 0.0000 | 0.0255 |
| 2 | 0.1716 | 0.0265 |
| 4 | 0.3403 | 0.0295 |
| 6 | 0.5007 | 0.0348 |
| 8 | 0.6455 | 0.0430 |
| 10 | 0.7632 | 0.0554 |
| 12 | 0.8359 | 0.0750 |
| 13 | 0.8478 | 0.0892 |
| 14 | 0.8422 | 0.1072 |
| 15 | 0.8266 | 0.1282 |
| 16 | 0.8033 | 0.1524 |

Angles of 13 deg and above were started from the 12 deg solution (an impulsive start at 14 deg gave a
start-up transient that never settled). The Cd values in this table are too high because of the
first-order schemes; do not quote them as converged.

## Reproduce
1. `python3 mesh/build_cgrid_2d.py` writes `mesh/naca0015_cgrid_r1p00.msh`.
2. In `naca0015_cgrid_case/`: `gmshToFoam ../mesh/naca0015_cgrid_r1p00.msh`, then set
   `front` and `back` to `empty` and `airfoil` to `wall` in `constant/polyMesh/boundary`.
3. `simpleFoam`. Angle runs: `scripts/run_alpha.sh`, `scripts/run_chain.sh`. Studies:
   `scripts/run_meshstudy.sh`, `scripts/run_schemestudy.sh`. Tables: `scripts/analyze_*.py`
   (run from the repository root).
4. For second-order runs, set `div(phi,U) bounded Gauss linearUpwind grad(U)` and
   `div(phi,k)`, `div(phi,omega)` to `bounded Gauss limitedLinear 1` in `system/fvSchemes`.
   The case currently in `naca0015_cgrid_case/` still has first-order schemes.

## Remaining for Phase 1
- [ ] Check force-coefficient stationarity using consecutive time windows
- [ ] Review mesh sensitivity and decide whether further refinement is justified
- [ ] Extract and inspect C-grid pressure-coefficient distributions
- [ ] Complete or verify the second-order angle-of-attack sweep
- [ ] Select matching NACA 0015 experimental data near Re = 1.5e5 and compare Cl, Cd, and Cp where available
- [ ] Assess separation and stall behaviour; consider URANS and transition modelling if needed
- [ ] Freeze the baseline and document uncertainty

## Layout
`mesh/` mesh generation | `naca0015_cgrid_case/` current case (0, system, constant) |
`scripts/` run and analysis | `results/` tables | `archive/first_generation/` superseded work
