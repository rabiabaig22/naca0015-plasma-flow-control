# NACA 0015 Aerodynamic Simulation

## Project Overview

This project develops a computational fluid dynamics (CFD) baseline for a NACA 0015 airfoil using Python, Gmsh, and OpenFOAM. The longer-term project investigates aerodynamic flow control using dielectric barrier discharge (DBD) plasma actuators.

The current stage focuses on establishing and validating the baseline airflow around the airfoil before introducing plasma-actuator physics.

## Airfoil Geometry

| Parameter | Value |
|---|---|
| Airfoil | NACA 0015 |
| Chord length | 0.15 m |
| Maximum thickness ratio | 15% |
| Maximum thickness | Approximately 0.0225 m |
| Coordinate spacing | Cosine spacing |
| Trailing edge | Closed |

The airfoil coordinates are generated using Python and NumPy and exported as numerical coordinates in CSV format.

## Computational Mesh

The computational domain is generated using Gmsh from the airfoil coordinates.

The current mesh has the following characteristics:

- Farfield domain extending upstream, downstream, and vertically around the airfoil.
- Local mesh refinement around the airfoil.
- Named physical boundaries for the airfoil, inlet, outlet, top and bottom farfield, and front and back surfaces.
- Thin extrusion of 0.002 m with one cell layer through the extrusion direction.
- Prism volume elements.
- Gmsh MSH2 export format.

### OpenFOAM mesh verification

The regenerated mesh was imported into OpenFOAM v2412 using `gmshToFoam`.

The imported mesh contains:

| Property | Result |
|---|---:|
| Cells | 93,604 |
| Cell type | Prism |
| Front and back patches | `empty` |
| Geometric directions | `(1 1 0)` |
| Solution directions | `(1 1 0)` |
| `checkMesh` | Mesh OK |

The front and back patches are configured as `empty`, so OpenFOAM treats the case as a two-dimensional simulation.

**Current limitation:** Dedicated boundary-layer refinement and wall-resolution assessment, including \(y^+\), have not yet been completed.

## Generated Files

### Geometry
- `generate_naca0015.py`: Generates the airfoil coordinates and geometry plot.
- `naca0015_coordinates.csv`: Numerical airfoil coordinates.
- `naca0015_geometry.png`: Airfoil geometry visualisation.

### Mesh generation
- `mesh/build_domain_2d_extruded.py`: Generates the extruded computational domain and prism mesh.
- `mesh/naca0015_2d_extruded.msh`: Gmsh mesh imported into OpenFOAM.

### OpenFOAM case
- `naca0015_prism_case/`: Current prism-mesh case.
- `naca0015_prism_case/constant/polyMesh/`: Imported mesh and boundary definitions.
- `naca0015_prism_case/0/`: Initial field and boundary-condition files.
- `naca0015_prism_case/system/`: Solver configuration dictionaries.

## Flow Conditions

| Parameter | Value |
|---|---:|
| Freestream velocity | 15 m/s |
| Chord length | 0.15 m |
| Kinematic viscosity | 1.5 × 10⁻⁵ m²/s |
| Reynolds number | 150,000 |
| Initial angle of attack | 0° |
| Intended turbulence model | k-ω SST |

These are the intended initial baseline conditions. The solver configuration and resulting flow solution still require verification.

## Current Project Status

1. NACA 0015 airfoil geometry generated.
2. Coordinate dimensions and ordering checked.
3. Computational domain generated.
4. Extruded prism mesh generated using Gmsh.
5. Physical boundary groups defined and corrected.
6. Mesh imported into OpenFOAM v2412.
7. Front and back patches configured as `empty`.
8. `checkMesh` reports `Mesh OK`, with two active solution directions.

**The CFD simulation has not yet been run or validated against experimental data.**

## Next Steps

1. Verify all field boundary conditions against the imported mesh.
2. Review the OpenFOAM solver dictionaries and turbulence-model settings.
3. Confirm force-coefficient reference values and dimensional conventions.
4. Run the initial baseline simulation using `simpleFoam`.
5. Assess residuals, force convergence, and physical plausibility.
6. Check near-wall resolution and \(y^+\).
7. Compare lift and drag results with published experimental data at matching Reynolds numbers.
8. Establish the validated no-plasma baseline before introducing DBD plasma-actuator physics.

## Computing Environment

- OpenFOAM v2412
- Gmsh 4.14.0
- Python 3.14.4
- NumPy 2.3.5
- Matplotlib 3.10.7
- Ubuntu on WSL2
- ParaView
