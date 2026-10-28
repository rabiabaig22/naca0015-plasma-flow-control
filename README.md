# NACA 0015 Baseline CFD Project

## Project objective
Develop and validate a baseline CFD simulation of a NACA 0015
airfoil before investigating plasma effects.

## Phase 1: Airfoil geometry generation

Status: Geometry generated. Mesh not yet created.

### Parameters
1. Airfoil: NACA 0015
2. Chord length: 0.15 m
3. Thickness ratio: 15%
4. Coordinate spacing: Cosine spacing
5. Trailing edge: Closed
6. Coordinate generation: Python and NumPy
7. Plotting: Matplotlib

### Generated files
1. generate_naca0015.py
   Script used to generate the coordinates and plot.

2. naca0015_coordinates.csv
   Numerical airfoil coordinates in metres.

3. naca0015_geometry.png
   Plot of the generated upper and lower surfaces.

### Current observations
The script generated an airfoil-shaped geometry.

The coordinate distribution and thickness values still need
numerical verification before mesh generation.

### Next steps
1. Verify the chord length and maximum thickness.
2. Inspect the coordinate ordering and trailing edge.
3. Construct the C-grid mesh.
4. Check mesh quality using OpenFOAM.
5. Run the baseline simulation and assess convergence.
6. Compare results with published data at a matching Reynolds number.

## Environment
OpenFOAM: v2412
Python: 3.14.4
NumPy: 2.3.5
Matplotlib: 3.10.7
