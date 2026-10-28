# NACA 0015 Plasma Flow Control Project Progress

## Phase 0: Environment Setup
- OpenFOAM and ParaView commands verified in Ubuntu WSL2.

## Phase 1: Geometry Generation and Validation
- Generated NACA 0015 coordinates using Python.
- Chord length: 0.15 m.
- Maximum thickness: 0.022502 m.
- Maximum thickness ratio: 15.002%.
- Coordinate endpoints coincide at the leading edge.
- One coordinate was found at maximum x = 0.15 m, with y = 0.
- Vertical gap at maximum x: 0 m.
- Geometry checks are preliminary; coordinate ordering and the plotted profile still require review.

## Phase 2: GitHub Setup
- Git repository initialized and initial project files pushed to GitHub.
- SSH authentication configured.

## Phase 3: Mesh Preparation
- Pending: inspect the geometry plot and coordinate ordering.
- Pending: select domain boundaries and mesh resolution.
- Pending: create and validate the OpenFOAM mesh.

## Phase 4: Baseline CFD
- Pending: establish flow conditions, run the solver, and assess convergence.
