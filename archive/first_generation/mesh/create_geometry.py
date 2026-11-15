
import numpy as np
from pathlib import Path

project = Path.home() / "OpenFOAM" / "naca0015-baseline"
csv_path = project / "naca0015_coordinates.csv"
geo_path = project / "mesh" / "airfoil_points.geo"

coords = np.loadtxt(csv_path, delimiter=",", skiprows=1)

if coords.shape != (401, 2):
    raise ValueError(
        f"Expected 401 coordinate pairs, got {coords.shape}"
    )

if not np.isfinite(coords).all():
    raise ValueError("Coordinates contain non-finite values")

if not np.isclose(coords[:, 0].min(), 0.0):
    raise ValueError("Unexpected minimum x-coordinate")

if not np.isclose(coords[:, 0].max(), 0.15):
    raise ValueError("Expected chord length of 0.15 m")

lines = [
    "// Airfoil boundary points generated from the validated CSV"
]

for i, (x, y) in enumerate(coords, start=1):
    lines.append(
        f"Point({i}) = {{{x:.12g}, {y:.12g}, 0, 0.0002}};"
    )

geo_path.write_text("\n".join(lines) + "\n")

print(f"Read {len(coords)} points from {csv_path}")
print(f"Wrote airfoil point definitions to {geo_path}")
print("Original CSV remains unchanged.")
 
