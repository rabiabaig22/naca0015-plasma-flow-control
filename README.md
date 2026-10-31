# NACA 0015 Aerodynamic Simulation

## Project Overview

This project develops a computational fluid dynamics (CFD) baseline for a NACA 0015 airfoil using Python, Gmsh, and OpenFOAM. The objective is to generate the airfoil geometry, construct a computational domain, develop a suitable mesh, and investigate its aerodynamic behaviour under defined flow conditions.

## Airfoil Geometry

| Parameter | Value |
|---|---|
| Airfoil | NACA 0015 |
| Chord length | 0.15 m |
| Maximum thickness ratio | 15% |
| Coordinate spacing | Cosine spacing |
| Trailing edge | Closed |
| Coordinate generation | Python and NumPy |

The geometry was generated using a custom Python script and exported as numerical coordinates in CSV format.

## Mesh Generation

The computational domain was generated using Gmsh from the original airfoil coordinates.

Current mesh characteristics:

- Thin 3D extrusion for a quasi-2D simulation.
- Farfield domain extending upstream, downstream, and vertically around the airfoil.
- Named physical boundaries for the airfoil, inlet, outlet, and farfield surfaces.
- Physical volume assigned to the fluid region.
- Approximately 167,414 prism volume elements.
- Mesh exported in Gmsh MSH2 format.

The mesh was subsequently imported into OpenFOAM v2412 using `gmshToFoam`.

**Current limitation:** Dedicated boundary-layer refinement has not yet been implemented. The front and back patches also require conversion to `empty` before the intended 2D simulation can proceed.

## Generated Files

### Geometry
- `generate_naca0015.py`: Generates airfoil coordinates and geometry plots.
- `naca0015_coordinates.csv`: Numerical coordinates in metres.
- `naca0015_geometry.png`: Airfoil geometry visualisation.

### Mesh generation
- `mesh/build_domain.py`: Original 2D domain-generation script.
- `mesh/build_domain_3d.py`: Generates the thin 3D computational domain.
- `mesh/airfoil_points.geo`: Airfoil geometry in Gmsh format.
- `mesh/naca0015_domain_3d.geo`: Generated 3D domain.
- `mesh/naca0015_final.msh`: Final generated Gmsh mesh.

### OpenFOAM case
- `naca0015_final_case/constant/polyMesh/`: Imported OpenFOAM mesh.
- `naca0015_final_case/system/controlDict`: Initial solver control configuration.

## Flow Conditions

| Parameter | Value |
|---|---:|
| Freestream velocity | 15 m/s |
| Chord length | 0.15 m |
| Kinematic viscosity | 1.5 × 10⁻⁵ m²/s |
| Reynolds number | 150,000 |
| Initial angle of attack | 0° |
| Intended turbulence model | k-ω SST |

## Current Project Status

1. Airfoil geometry generated.
2. Coordinate dimensions and ordering checked.
3. Computational domain generated.
4. 3D mesh generated using Gmsh.
5. Physical boundary groups defined.
6. Mesh imported into OpenFOAM.
7. Initial mesh visualisation performed in ParaView.

**The CFD simulation has not yet been run.** Mesh quality, boundary conditions, and near-wall resolution still require further validation.

## Next Steps

1. Correct the front and back boundary patch types for quasi-2D simulation.
2. Evaluate mesh quality using `checkMesh`.
3. Introduce appropriate near-wall boundary-layer refinement.
4. Estimate and verify wall \(y^+\).
5. Configure velocity, pressure, and turbulence boundary conditions.
6. Run the baseline simulation using `simpleFoam`.
7. Assess convergence and aerodynamic coefficients.
8. Compare the results with published experimental or numerical data at matching Reynolds numbers.

## Computing Environment

- OpenFOAM v2412
- Gmsh 4.14.0
- Python 3.14.4
- NumPy 2.3.5
- Matplotlib 3.10.7
- Ubuntu on WSL2
- ParaView


