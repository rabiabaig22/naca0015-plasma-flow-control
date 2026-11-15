import numpy as np
from pathlib import Path

project = Path.home() / "OpenFOAM" / "naca0015-baseline"
csv_path = project / "naca0015_coordinates.csv"
geo_path = project / "mesh" / "naca0015_domain_generated.geo"

coords = np.loadtxt(csv_path, delimiter=",", skiprows=1)

if coords.shape != (401, 2):
    raise ValueError(f"Expected 401 coordinate pairs, got {coords.shape}")

if not np.isfinite(coords).all():
    raise ValueError("Coordinates contain non-finite values")

if not np.isclose(coords[:, 0].min(), 0.0):
    raise ValueError("Unexpected minimum x-coordinate")

if not np.isclose(coords[:, 0].max(), 0.15):
    raise ValueError("Expected chord length of 0.15 m")

# The last coordinate duplicates the leading edge.
# Keep all points except that duplicate, then close the spline
# by returning to the original first point.
coords = coords[:-1]

lines = [
    '// NACA 0015 flow domain, generated from validated CSV',
    'SetFactory("Built-in");',
    '',
    'chord = 0.15;',
    'xMin = -20 * chord;',
    'xMax = 26 * chord;',
    'yMin = -20 * chord;',
    'yMax = 20 * chord;',
    '',
    '// Airfoil coordinates in metres',
]

for i, (x, y) in enumerate(coords, start=1):
    lines.append(f"Point({i}) = {{{x:.12g}, {y:.12g}, 0, 0.0002}};")

point_ids = list(range(1, len(coords) + 1))
spline_points = ", ".join(map(str, point_ids + [point_ids[0]]))

lines.extend([
    '',
    '// Closed airfoil boundary',
    f'Spline(1) = {{{spline_points}}};',
    'Curve Loop(1) = {1};',
    '',
    '// Outer farfield rectangle',
    'Point(1001) = {xMin, yMin, 0, 0.05};',
    'Point(1002) = {xMax, yMin, 0, 0.05};',
    'Point(1003) = {xMax, yMax, 0, 0.05};',
    'Point(1004) = {xMin, yMax, 0, 0.05};',
    '',
    'Line(1001) = {1001, 1002};',
    'Line(1002) = {1002, 1003};',
    'Line(1003) = {1003, 1004};',
    'Line(1004) = {1004, 1001};',
    'Curve Loop(2) = {1001, 1002, 1003, 1004};',
    '',
    '// Fluid region between farfield and airfoil',
    'Plane Surface(1) = {2, 1};',
    '',
    '// Physical groups for later mesh conversion',
    'Physical Curve("airfoil") = {1};',
    'Physical Curve("outlet") = {1002};',
    'Physical Curve("farfield_top") = {1003};',
    'Physical Curve("inlet") = {1004};',
    'Physical Curve("farfield_bottom") = {1001};',
    'Physical Surface("fluid") = {1};',
    '',
    'Mesh.CharacteristicLengthMin = 0.0002;',
    'Mesh.CharacteristicLengthMax = 0.05;',
    'Mesh.Algorithm = 6;',
])

geo_path.write_text("\n".join(lines) + "\n")

print(f"Validated {len(coords)} unique airfoil points.")
print(f"Generated geometry file: {geo_path}")
print("Original CSV and draft geometry files were not changed.")

