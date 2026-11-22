# NACA 0015 Aerodynamic Simulation

## Project Overview
CFD baseline for a NACA 0015 airfoil using Python, Gmsh and OpenFOAM (v2412).
The longer-term goal is aerodynamic flow control with dielectric barrier discharge
(DBD) plasma actuators. The current stage is a no-plasma baseline: a fully turbulent
k-omega SST angle-of-attack sweep and a k-omega SST gamma-ReTheta (kOmegaSSTLM)
transition-model study.

## Airfoil and flow conditions
| Parameter | Value |
|---|---|
| Airfoil | NACA 0015, closed trailing edge, cosine spacing |
| Chord | 0.15 m |
| Freestream velocity | 15 m/s |
| Kinematic viscosity | 1.5e-5 m2/s |
| Reynolds number | 150,000 |
| Solver | simpleFoam (steady, incompressible RANS) |

## Repository layout
- archive/first_generation/: first prism-mesh case and mesh scripts (extruded
  2D prism mesh, 93,604 cells, gmshToFoam, checkMesh OK). Kept for reference.
- alpha_sweep_nfwd48/: fully turbulent k-omega SST sweep (nfwd48 mesh).
- sstlm_4angle_nfwd48/: kOmegaSSTLM cases at 0, 4, 8, 14 deg.
- scripts/: run scripts, e.g. scripts/run_sstlm_one.sh <angle>.
- Meshes (constant/polyMesh) are not tracked in git.
  Regenerate with: not yet documented (see mesh/ for the generation scripts).
- Current mesh: not yet documented.

## Fully turbulent baseline (k-omega SST, nfwd48 mesh)
Final iteration values, Cl / Cd:

| alpha (deg) | Cl / Cd |
|---|---|
| 0  | 0.000 / 0.0169 |
| 4  | 0.351 / 0.0185 |
| 8  | 0.696 / 0.0241 |
| 14 | 0.985 / 0.0551 |

## kOmegaSSTLM 4-angle study
Setup: steady simpleFoam, kOmegaSSTLM (ReThetat, gammaInt), 4000 iterations, each
case started from the fully turbulent solution above.

Status: preliminary. The steady solver does not settle with the transition model.
Statistics over iterations 3000-4000:

| alpha | Cl mean | Cl min-max | Cd mean | Cd min-max |
|---|---|---|---|---|
| 4  | 0.4875 | 0.456-0.514 | 0.01723 | 0.0156-0.0184 |
| 8  | 0.7212 | 0.704-0.742 | 0.02373 | 0.0216-0.0266 |
| 14 | 0.8328 | 0.045-1.414 | 0.2314  | 0.101-0.403   |

With the original relaxation factors, Cl and Cd oscillate at all angles, most strongly at 14 deg (switching between
attached and separated flow). These are not converged steady values.

a04 limit cycle (original relaxation, later shown to be numerical): regular cycle of about 60 iterations, Cl 0.46-0.51. The mean over
8 whole cycles (iterations 3500-3979) is Cl = 0.4846. This is a pseudo-time mean and
should not be compared with experiment as a steady value.

Relaxation test (a04): continued from iteration 4000 to 6000 with lower factors
(p 0.2; U, k, omega, ReThetat, gammaInt 0.5; previously p 0.3 and 0.7).
Result: the cycle disappeared. Over iterations 5500-6000 Cl = 0.5226 (range 0.5195-0.5272, about +-0.4%) and Cd = 0.01716. The oscillation appears to have been numerical (relaxation-dependent). The settled value is not yet validated against data. The settled Cl is about 8% above the old cycle mean (0.4846).

## Current limitations
- Transition-model runs are unsteady in steady mode; a14 especially.
- Wall resolution (y+) has not been assessed: not yet checked.
- No comparison with experimental data at Re = 150,000 yet.

## Next steps
1. Finish the relaxation test and decide between lower relaxation and transient pimpleFoam.
2. Check y+ and mesh sensitivity.
3. Compare Cl and Cd with published data at matching Reynolds number.
4. Establish the validated no-plasma baseline before adding DBD plasma-actuator physics.

## Computing environment
OpenFOAM v2412, Gmsh 4.14.0, Python 3.14.4, NumPy 2.3.5, Matplotlib 3.10.7,
Ubuntu on WSL2, ParaView.

## Lower-relaxation results (p 0.2; U, k, omega, ReThetat, gammaInt 0.5; iterations 5500-6000)
| alpha | Cl mean | Cl min-max | Cd mean | Status |
|---|---|---|---|---|
| 4  | 0.5226 | 0.5195-0.5272 | 0.01716 | settled (+-0.4%) |
| 8  | 0.7360 | 0.7342-0.7388 | 0.02297 | settled (+-0.3%) |
| 14 | 0.8422 | 0.6423-1.0234 | 0.1493  | unsteady, not a converged value |

The 4 and 8 deg oscillations seen with the original relaxation factors were numerical.
At 14 deg Cl still swings between about 0.64 and 1.02, so the flow is probably
physically unsteady near stall and steady simpleFoam cannot give a single value.
The settled 4 and 8 deg values are not yet validated against experimental data.
Fully turbulent values for comparison: Cl 0.351 (4 deg), 0.696 (8 deg), 0.985 (14 deg).

## Comparison with NeuralFoil (surrogate for XFOIL, Re = 150000, scripts/neuralfoil_ref.py)
Inlet Tu is about 0.5% (k = 0.0084375, U = 15 m/s), roughly Ncrit 4.3 by Mack's correlation;
Ncrit 9 is a quiet-tunnel bound. XFOIL 6.99 from apt crashed (SIGFPE), so a surrogate was used.

| alpha | Cl fully turbulent | Cl kOmegaSSTLM | NeuralFoil N=4.3 | NeuralFoil N=9 |
|---|---|---|---|---|
| 4  | 0.351 | 0.523 | 0.454 | 0.628 |
| 8  | 0.696 | 0.736 | 0.887 | 0.902 |
| 14 | 0.985 | unsteady | 1.063 | 1.147 |

4 deg lies between the two references. At 8 deg the CFD Cl is about 17% below both and the
4-8 deg lift slope (0.054/deg) is about half the reference slope, so the CFD is not yet validated.
Open checks: y+, domain size, Cp at 8 deg. NeuralFoil is a surrogate with its own uncertainty.

## Setup checks (sstlm a08, lower relaxation)
- y+ on airfoil: min 0.062, average 0.75, max 2.6, so the wall is resolved.
- Force coefficients: liftDir/dragDir are perpendicular/parallel to U at 8 deg, Aref = 0.0003, magUInf = 15.
- Domain: 20 chords upstream/above/below, 26 downstream. Estimated circulation effect on Cl about 2%.
- Mesh: 34,500 cells. Surface resolution and mesh convergence not yet tested.
- The NeuralFoil reference is a surrogate and may be inaccurate (its 4 deg Cl exceeds the inviscid estimate),
  so the comparison above is indicative only. Experimental data is needed for validation.

## Comparison with Sandia SAND80-2114 (NACA 0015, Re = 160000, results/ref_sandia_re160k.csv)
The pre-stall values in that table are computed (Eppler/PROFILE), not measured; values were
read from OCR of the PDF and must be checked against Table 3. Measured data exist only at Re >= 0.36e6.

| alpha | Cl ref | Cl fully turbulent | Cl kOmegaSSTLM (48 mesh) |
|---|---|---|---|
| 4 | 0.440 | 0.351 (-20%) | 0.523 (+19%) |
| 8 | 0.785 | 0.696 (-11%) | 0.736 (-6%); 0.705 (-10%) on 72-cell-level mesh |

Cd is 19-31% above the reference for the transition runs. The pre-set tolerance (Cl 5%, Cd 15%)
is not met, so the baseline is NOT validated. The reference predicts stall near 10 deg, consistent
with the unsteady a14 runs.

## Mesh sensitivity of the transition model (8 deg, lower relaxation, results/mesh_study_sstlm_a08.csv)
| level | cells | Cl | Cd |
|---|---|---|---|
| r0p70_nfwd34 | 18,200 | 0.6791 | 0.02193 |
| r1p00_nfwd48 | 34,500 | 0.7360 | 0.02297 |
| r1p50_nfwd72 | 72,750 | 0.7048 | 0.02525 |

Cl is non-monotonic (spread about +-4% around 0.71) and Cd increases at every refinement, so the
solution is not in the asymptotic range and no Richardson extrapolation is reported.
The 96-level mesh (r2p00_nfwd96) failed checkMesh (zero-area faces, negative volumes) and was not run.
Cl is 10-14% below the Sandia Re = 160k reference (0.785) on all three meshes.
