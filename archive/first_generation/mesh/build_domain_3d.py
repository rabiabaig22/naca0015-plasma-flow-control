import numpy as np
from pathlib import Path

project = Path.home() / "OpenFOAM" / "naca0015-baseline"
csv_path = project / "naca0015_coordinates.csv"
geo_path = project / "mesh" / "naca0015_domain_3d.geo"

coords = np.loadtxt(csv_path, delimiter=",", skiprows=1)

if coords.shape != (401, 2):
    raise ValueError(f"Expected 401 coordinate pairs, got {coords.shape}")

if not np.isfinite(coords).all():
    raise ValueError("Coordinates contain non-finite values")

if not np.allclose(coords[0], coords[-1]):
    raise ValueError("Airfoil boundary is not closed")

if not np.isclose(coords[200, 0], 0.15):
    raise ValueError("Expected trailing edge at coordinate 200")

# Split the closed airfoil at the trailing edge.
upper = coords[:201]
lower = coords[200:400]

chord = 0.15
xmin, xmax = -20 * chord, 26 * chord
ymin, ymax = -20 * chord, 20 * chord
span = 0.001

lines = [
    'SetFactory("Built-in");',
    'Mesh.CharacteristicLengthMin = 0.0002;',
    'Mesh.CharacteristicLengthMax = 0.05;',
    'Mesh.Algorithm = 6;',
]

point_id = 1

for x, y in upper:
    lines.append(f"Point({point_id}) = {{{x:.12g},{y:.12g},0,0.0002}};")
    point_id += 1

upper_ids = list(range(1, point_id))
lines.append(f"Spline(1) = {{{','.join(map(str, upper_ids))}}};")

for x, y in lower[1:]:
    lines.append(f"Point({point_id}) = {{{x:.12g},{y:.12g},0,0.0002}};")
    point_id += 1

lower_ids = [201] + list(range(202, point_id)) + [1]
lines.append(f"Spline(2) = {{{','.join(map(str, lower_ids))}}};")

lines.extend([
    "Curve Loop(1) = {1,2};",
    f"Point(1001) = {{{xmin},{ymin},0,0.05}};",
    f"Point(1002) = {{{xmax},{ymin},0,0.05}};",
    f"Point(1003) = {{{xmax},{ymax},0,0.05}};",
    f"Point(1004) = {{{xmin},{ymax},0,0.05}};",
    "Line(1001) = {1001,1002};",
    "Line(1002) = {1002,1003};",
    "Line(1003) = {1003,1004};",
    "Line(1004) = {1004,1001};",
    "Curve Loop(2) = {1001,1002,1003,1004};",
    "Plane Surface(1) = {2,1};",
    "out[] = Extrude {0,0,0.001} {",
    "  Surface{1};",
    "  Layers{1};",
    "  Recombine;",
    "};",
    'Physical Volume("fluid") = {out[1]};',
    'Physical Surface("front") = {1};',
    'Physical Surface("back") = {out[0]};',
    'Physical Surface("airfoil") = {out[6],out[7]};',
    'Physical Surface("outlet") = {out[3]};',
    'Physical Surface("farfield_top") = {out[4]};',
    'Physical Surface("inlet") = {out[5]};',
    'Physical Surface("farfield_bottom") = {out[2]};',
    "Mesh 3;",
])

geo_path.write_text("\n".join(lines) + "\n")

print("Validated 401 airfoil coordinates.")
print("Generated:", geo_path)
print("Extrusion thickness:", span, "m")
