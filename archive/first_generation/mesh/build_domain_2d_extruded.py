import numpy as np
import gmsh
from pathlib import Path

project = Path.home() / "OpenFOAM" / "naca0015-baseline"
csv_path = project / "naca0015_coordinates.csv"
mesh_path = project / "mesh" / "naca0015_2d_extruded.msh"

coords = np.loadtxt(csv_path, delimiter=",", skiprows=1)

if coords.shape != (401, 2):
    raise ValueError("Expected 401 airfoil coordinate pairs")

coords = coords[:-1]

gmsh.initialize()
gmsh.model.add("NACA0015_2D_extruded")

points = [
    gmsh.model.geo.addPoint(float(x), float(y), 0, 0.002)
    for x, y in coords
]

airfoil = gmsh.model.geo.addSpline(points + [points[0]])

chord = 0.15
xmin, xmax = -20 * chord, 26 * chord
ymin, ymax = -20 * chord, 20 * chord

p1 = gmsh.model.geo.addPoint(xmin, ymin, 0, 0.05)
p2 = gmsh.model.geo.addPoint(xmax, ymin, 0, 0.05)
p3 = gmsh.model.geo.addPoint(xmax, ymax, 0, 0.05)
p4 = gmsh.model.geo.addPoint(xmin, ymax, 0, 0.05)

bottom = gmsh.model.geo.addLine(p1, p2)
outlet = gmsh.model.geo.addLine(p2, p3)
top = gmsh.model.geo.addLine(p3, p4)
inlet = gmsh.model.geo.addLine(p4, p1)

outer = gmsh.model.geo.addCurveLoop(
    [bottom, outlet, top, inlet]
)
inner = gmsh.model.geo.addCurveLoop([airfoil])

fluid = gmsh.model.geo.addPlaneSurface([outer, inner])

gmsh.model.geo.synchronize()

distance = gmsh.model.mesh.field.add("Distance")
gmsh.model.mesh.field.setNumbers(
    distance, "CurvesList", [airfoil]
)
gmsh.model.mesh.field.setNumber(distance, "Sampling", 200)

threshold = gmsh.model.mesh.field.add("Threshold")
gmsh.model.mesh.field.setNumber(threshold, "InField", distance)
gmsh.model.mesh.field.setNumber(threshold, "SizeMin", 0.002)
gmsh.model.mesh.field.setNumber(threshold, "SizeMax", 0.05)
gmsh.model.mesh.field.setNumber(threshold, "DistMin", 0.005)
gmsh.model.mesh.field.setNumber(threshold, "DistMax", 0.15)
gmsh.model.mesh.field.setAsBackgroundMesh(threshold)

gmsh.option.setNumber("Mesh.Algorithm", 6)
gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)

gmsh.model.mesh.generate(2)

extruded = gmsh.model.geo.extrude(
    [(2, fluid)],
    0, 0, 0.002,
    numElements=[1],
    heights=[1],
    recombine=True
)

gmsh.model.geo.synchronize()
gmsh.model.mesh.generate(3)

back_surface = extruded[0][1]
volume = extruded[1][1]

side_surfaces = [
    item[1] for item in extruded[2:] if item[0] == 2
]

gmsh.model.addPhysicalGroup(2, [fluid], name="front")
gmsh.model.addPhysicalGroup(2, [back_surface], name="back")
gmsh.model.addPhysicalGroup(3, [volume], name="fluid")

print("EXTRUDED SIDE SURFACES:")

tol = 0.002

for surface in side_surfaces:
    xmin_b, ymin_b, zmin_b, xmax_b, ymax_b, zmax_b = (
        gmsh.model.getBoundingBox(2, surface)
    )

    print(
        f"Surface {surface}: "
        f"{(xmin_b, ymin_b, zmin_b, xmax_b, ymax_b, zmax_b)}"
    )

    if zmax_b - zmin_b < 0.0009:
        continue

    width = xmax_b - xmin_b
    height = ymax_b - ymin_b

    if xmax_b < 0.151 and xmin_b > -0.002:
        name = "airfoil"
    elif width < tol and abs(xmin_b - xmin) < tol:
        name = "inlet"
    elif width < tol and abs(xmax_b - xmax) < tol:
        name = "outlet"
    elif height < tol and abs(ymin_b - ymin) < tol:
        name = "farfield_bottom"
    elif height < tol and abs(ymax_b - ymax) < tol:
        name = "farfield_top"
    else:
        raise ValueError(
            f"Unclassified boundary surface: {surface}"
        )

    gmsh.model.addPhysicalGroup(2, [surface], name=name)
    print(f"Assigned surface {surface} as {name}")

gmsh.write(str(mesh_path))
gmsh.finalize()

print("One-cell-thick mesh generated:")
print(mesh_path)
