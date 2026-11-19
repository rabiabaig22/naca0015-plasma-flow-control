# NACA 0015 CFD Project Progress Log

## 31 October 2026

### Completed
- Generated NACA 0015 airfoil geometry using Python and NumPy.
- Created numerical airfoil coordinates with cosine spacing.
- Generated the computational domain using Gmsh.
- Created a thin 3D mesh for a quasi-2D simulation.
- Generated approximately 167,414 prism volume elements.
- Defined physical boundary groups for the airfoil, inlet, outlet, farfield, front, and back.
- Imported the Gmsh mesh into OpenFOAM v2412.
- Opened the imported mesh in ParaView for visual inspection.
- Updated the project README.

### Current Status
The geometry and 3D mesh have been generated, and the mesh has been imported into OpenFOAM.

The mesh is not yet validated for simulation. The import reported undefined faces that require investigation.

### Remaining Work
1. Investigate undefined faces and correct boundary patch types.
2. Validate mesh quality using checkMesh.
3. Add near-wall boundary-layer refinement.
4. Check wall y+ resolution.
5. Configure and validate solver boundary conditions.
6. Run the baseline simulation using simpleFoam.
7. Assess convergence and aerodynamic coefficients.
8. Compare results with published data at a matching Reynolds number.

### Important Note
No validated CFD simulation or aerodynamic results have been produced yet.


### 1 November 2026
- Configured the k-omega SST turbulence model and required initial fields.
- Resolved the missing nut field.
- Started simpleFoam without the previous startup error.
- Convergence and aerodynamic results are not yet validated.
- A true 2D mesh with boundary-layer refinement remains necessary.

## 16 November 2026

### Completed: C-grid baseline and numerical studies

- Replaced the original unstructured prism mesh with a structured, mirror-symmetric C-grid consisting of hexahedral cells.
- Updated the farfield boundary conditions from symmetry planes to freestream conditions.
- Confirmed mesh validity with checkMesh for the baseline C-grid.
- Baseline lift at 0 degrees is approximately zero, with average y+ around 0.6 to 0.7.
- Compared first-order and second-order numerical schemes. Second-order schemes substantially reduced drag sensitivity to mesh refinement.
- Added independent airfoil, wake, and normal-resolution controls to the C-grid generator.
- Completed the second airfoil-resolution and point-distribution study at 0 and 4 degrees.

### Round 2 mesh study

| Variant | Cells | Cd at 0 degrees | Cd at 4 degrees |
|---|---:|---:|---:|
| Baseline, 150 airfoil points | 34,500 | 0.01906 | 0.02096 |
| 300 airfoil points | 55,200 | 0.01810 | 0.02005 |
| 450 airfoil points | 75,900 | 0.01712 | 0.01901 |
| 600 airfoil points | 96,600 | 0.01681 | 0.01856 |
| Bump 0.06 | 34,500 | 0.01838 | 0.02014 |
| Bump 0.25 | 34,500 | 0.01998 | 0.02211 |

- Increasing airfoil-surface resolution reduced Cd at both tested angles.
- The 450-to-600-point refinement produced smaller changes than the preceding refinements, but Cd is not yet demonstrated to be mesh-independent.
- Changing the airfoil point-distribution parameter also changed Cd by several percent, showing that surface point distribution is an important numerical sensitivity.
- Cl at 0 degrees remained approximately zero across all tested variants.
- At 4 degrees, Cl increased from 0.3592 on the baseline mesh to 0.3698 on the 600-point mesh.

### Current limitations

- The final 500-sample statistics have been calculated, but stationarity still needs to be checked against preceding time windows.
- Mesh independence has not been established.
- Pressure-coefficient distributions still need to be extracted and inspected for the C-grid cases.
- The aerodynamic results have not yet been validated against matching experimental data.
- The stall-angle prediction and full angle-of-attack sweep still require final review.

### Next steps

1. Check force-coefficient time-history stationarity for the mesh-study cases.
2. Review the surface mesh spacing and determine whether another refinement is justified.
3. Generate and inspect C-grid pressure-coefficient distributions.
4. Complete numerical verification and document remaining uncertainties.
5. Compare lift and drag against published experimental data at matching Reynolds number and flow conditions.
6. Finalize the no-plasma baseline before beginning plasma-actuator modelling.

### Project status

Phase 1, no-plasma CFD baseline. Currently in mesh-sensitivity and numerical-verification work. Experimental validation remains outstanding.

## Session summary (Nov 2026)
Setup: NACA0015 C-grid, OpenFOAM v2412 simpleFoam, kOmegaSST + Spalding, c=0.15 m, U=15 m/s, Re~1.5e5, span 0.002.
Cd(a=0): 150pts 0.01906 | 300 0.01810 | 450 0.01712 | 600 0.01681 | bump0.06 0.01838 | bump0.25 0.01998
Findings:
- Iterative drift <=0.035% (results/window_drift.txt); y+ avg ~0.65, max ~2 in all cases.
- Not mesh independent; 300->450 step > 150->300 (not asymptotic).
- --bump = Gmsh Bump on c1/c8 (surface clustering). LE ds/c: 0.00063/0.00118/0.00223 (bump 0.06/0.12/0.25).
- Cd split (results/cd_split.txt): Cd_p 0.00630/0.00698/0.00785 (bump 0.06/0.12/0.25), Cd_v flat ~0.0121.
  kaf4: Cd_p 0.00573, Cd_v 0.01124 (split total 0.01697 vs solver 0.01681, 1% gap unexplained).
- Bump sensitivity is pressure drag; nose friction is NOT the cause (results/cf_by_region.txt).
Open: cdp_raw.py on baseline; add sampleAirfoil to other cases; Cd_p by chord region; custom curve only if justified;
      checkMesh counts; residuals; wake/N_NORM sensitivity; experimental comparison (Re caveat).
Method notes: ESI forces needs system/forcesSplit with top-level entries; -func forces(...) does not work; wall p is zeroGradient.
Cd_p by region (results/cdp_owner.txt, validated vs forces): bump0.25-bump0.06 diff 0.00154 is ~all in x/c<10%;
aft half (x/c>50%) changes <=0.0004 in every case. LE and TE spacing are collinear across the 4 meshes -> need decoupled test.
Next: split c1/c8 at x/c=0.10, vary points in forward 10% only (32/48/64 per surface), aft fixed, N_AF=150.
Note: sampleAirfoil uses old 'sampledSurfaces' (v2412 wants 'surfaces'); cdp_owner.py needs no sampling.
Split-curve test: mesh/build_cgrid_2d.py now has --nfwd (split at x/c=0.10, progression r_fwd=1.04 forward, aft ratio matched for continuous ds).
nfwd 32/48/64, 150 pts, 34,500 cells each. LE ds/c 0.00196/0.00088/0.00043; TE ds/c 0.0089/0.0133/0.0188. Compare against each other, not the old baseline.
Mirror check in generator is too strict at 1e-9 (original fails too; ~420 unmatched at 1e-7). Gate on Cl(alpha=0)~0 instead.
Run via scripts/run_nfwd.sh (detached, setsid nohup); results via scripts/analyze_nfwd.sh (refuses to run until 4000/p exists in all three).
Lesson: never run post-processing on cases mid-run; forces reads the latest time dir.
