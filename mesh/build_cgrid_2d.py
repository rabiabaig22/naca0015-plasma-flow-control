r"""
Structured, mirror-symmetric C-grid for a NACA 0015 (one-cell-thick extrusion).
Upper and lower halves use identical transfinite settings; lower airfoil is the
exact mirror of the upper one. Sharp trailing edge. Cut line in front of LE.

Usage:
    python3 build_cgrid_2d.py                 # level 1 (baseline)
    python3 build_cgrid_2d.py --refine 1.5    # finer level
    python3 build_cgrid_2d.py --refine 0.7    # coarser level
"""
import argparse
import math
from pathlib import Path

import numpy as np
import gmsh

project = Path.home() / "OpenFOAM" / "naca0015-baseline"

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=str(project / "naca0015_coordinates.csv"))
ap.add_argument("--out", default=None)
ap.add_argument("--refine", type=float, default=1.0)
ap.add_argument("--yfirst", type=float, default=3.0e-5)
ap.add_argument("--growth", type=float, default=1.15)
ap.add_argument("--bump", type=float, default=0.12)
ap.add_argument("--kaf", type=float, default=None)
ap.add_argument("--kwake", type=float, default=None)
ap.add_argument("--knorm", type=float, default=None)
ap.add_argument("--rfar", type=float, default=20.0)
ap.add_argument("--youtlet", type=float, default=2.0e-3)
args = ap.parse_args()

f = args.refine
tag = f"{f:.2f}".replace(".", "p")
mesh_path = Path(args.out) if args.out else project / "mesh" / f"naca0015_cgrid_r{tag}.msh"

CHORD = 0.15
R = args.rfar * CHORD
X_OUT = max(26.0, args.rfar + 6.0) * CHORD
Z_THK = 0.002

kaf = args.kaf or f
kwake = args.kwake or f
knorm = args.knorm or f
N_AF = int(round(150 * kaf))
N_TOP = int(round(40 * kaf))
N_WAKE = int(round(100 * kwake))
R_WAKE = 1.05 ** (1.0 / kwake)
GROWTH = 1.0 + (args.growth - 1.0) / knorm
if N_TOP >= N_AF:
    raise ValueError("N_TOP must be smaller than N_AF")

N_NORM = int(math.ceil(math.log(1 + R * (GROWTH - 1) / args.yfirst) / math.log(GROWTH)))
h1 = R * (GROWTH - 1) / (GROWTH ** N_NORM - 1)


def solve_growth(L, n, h):
    lo, hi = 1.0 + 1e-9, 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if L * (mid - 1) / (mid ** n - 1) > h:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


R_OUT = solve_growth(R, N_NORM, args.youtlet)
print(f"Outlet first cell {args.youtlet:.1e} m, growth {R_OUT:.4f}")

xy = np.loadtxt(args.csv, delimiter=",", skiprows=1)
xy[:, 0] -= xy[:, 0].min()
span = xy[:, 0].max()
if abs(span - CHORD) > 1e-3 * CHORD:
    print(f"NOTE: coordinate chord = {span:.6g}, scaling to {CHORD}")
    xy *= CHORD / span

up = xy[xy[:, 1] > 1e-9]
up = up[np.argsort(up[:, 0])]
y_te = up[-1, 1]
if y_te > 1e-6:
    print(f"NOTE: open trailing edge (half-thickness {y_te:.3e} m); "
          "closing it with a linear correction so the TE is sharp.")
    up[:, 1] -= y_te * up[:, 0] / CHORD
inner = up[(up[:, 0] > 1e-7) & (up[:, 0] < CHORD - 1e-7)]
keep = np.concatenate(([True], np.diff(inner[:, 0]) > 1e-7))
inner = inner[keep]
print(f"Upper-surface interior points: {len(inner)}")

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 1)
gmsh.model.add("NACA0015_Cgrid")
geo = gmsh.model.geo


def P(x, y):
    return geo.addPoint(float(x), float(y), 0.0, 1.0)


O = P(0, 0)
T = P(CHORD, 0)
up_pts = [O] + [P(x, y) for x, y in inner] + [T]
lo_pts = [O] + [P(x, -y) for x, y in inner] + [T]
c1 = geo.addSpline(up_pts)
c8 = geo.addSpline(lo_pts)

A, B, F = P(CHORD, R), P(0, R), P(-R, 0)
Am, Bm = P(CHORD, -R), P(0, -R)
W, Wt, Wb = P(X_OUT, 0), P(X_OUT, R), P(X_OUT, -R)

c2 = geo.addLine(T, A)
c3 = geo.addLine(A, B)
c4 = geo.addCircleArc(B, O, F)
c9 = geo.addLine(O, F)
c7 = geo.addLine(T, Am)
c6 = geo.addLine(Am, Bm)
c5 = geo.addCircleArc(F, O, Bm)
c10 = geo.addLine(T, W)
c11 = geo.addLine(W, Wt)
c12 = geo.addLine(A, Wt)
c13 = geo.addLine(W, Wb)
c14 = geo.addLine(Am, Wb)

s_up = geo.addPlaneSurface([geo.addCurveLoop([c1, c2, c3, c4, -c9])])
s_lo = geo.addPlaneSurface([geo.addCurveLoop([c8, c7, c6, -c5, -c9])])
s_wu = geo.addPlaneSurface([geo.addCurveLoop([c10, c11, -c12, -c2])])
s_wl = geo.addPlaneSurface([geo.addCurveLoop([c10, c13, -c14, -c7])])
base_surfaces = [s_up, s_lo, s_wu, s_wl]

tfc = geo.mesh.setTransfiniteCurve
for c in (c1, c8):
    tfc(c, N_AF + 1, "Bump", args.bump)
for c in (c3, c6):
    tfc(c, N_TOP + 1)
for c in (c4, c5):
    tfc(c, N_AF - N_TOP + 1)
for c in (c2, c7, c9):
    tfc(c, N_NORM + 1, "Progression", GROWTH)
for c in (c11, c13):
    tfc(c, N_NORM + 1, "Progression", R_OUT)
for c in (c10, c12, c14):
    tfc(c, N_WAKE + 1, "Progression", R_WAKE)

tfs = geo.mesh.setTransfiniteSurface
tfs(s_up, "Left", [O, T, A, F])
tfs(s_lo, "Left", [O, T, Am, F])
tfs(s_wu, "Left", [T, W, Wt, A])
tfs(s_wl, "Left", [T, W, Wb, Am])
for s in base_surfaces:
    geo.mesh.setRecombine(2, s)

geo.extrude([(2, s) for s in base_surfaces], 0, 0, Z_THK,
            numElements=[1], heights=[1], recombine=True)
geo.synchronize()

patch_of_curve = {
    c1: "airfoil", c8: "airfoil",
    c4: "inlet", c5: "inlet",
    c11: "outlet", c13: "outlet",
    c3: "farfield_top", c12: "farfield_top",
    c6: "farfield_bottom", c14: "farfield_bottom",
}
interior_curves = {c2, c7, c9, c10}
orig_curves = set(patch_of_curve) | interior_curves

groups = {n: [] for n in
          ("airfoil", "inlet", "outlet", "farfield_top", "farfield_bottom")}
front, back = list(base_surfaces), []

for dim, s in gmsh.model.getEntities(2):
    if s in base_surfaces:
        continue
    bnd = {abs(t) for _, t in
           gmsh.model.getBoundary([(2, s)], combined=False, oriented=False)}
    hit = bnd & orig_curves
    if not hit:
        back.append(s)
    elif len(hit) == 1:
        c = next(iter(hit))
        if c in patch_of_curve:
            groups[patch_of_curve[c]].append(s)
    else:
        raise RuntimeError(f"Surface {s} touches several base curves: {hit}")

if len(back) != len(base_surfaces):
    raise RuntimeError(f"Expected {len(base_surfaces)} back surfaces, got {len(back)}")
for name, tags in groups.items():
    if not tags:
        raise RuntimeError(f"No surfaces assigned to patch {name}")

gmsh.model.addPhysicalGroup(2, front, name="front")
gmsh.model.addPhysicalGroup(2, back, name="back")
for name, tags in groups.items():
    gmsh.model.addPhysicalGroup(2, tags, name=name)
vols = [t for d, t in gmsh.model.getEntities(3)]
gmsh.model.addPhysicalGroup(3, vols, name="fluid")

gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
gmsh.model.mesh.generate(3)

types, _, _ = gmsh.model.mesh.getElements(3)
n_hex = len(gmsh.model.mesh.getElementsByType(5)[0])
n_other = sum(len(gmsh.model.mesh.getElementsByType(t)[0]) for t in types if t != 5)
print(f"\nHexahedra: {n_hex}   other 3D elements: {n_other}  (must be 0)")

_, coords, _ = gmsh.model.mesh.getNodes()
pts = np.asarray(coords).reshape(-1, 3)
plane = pts[np.abs(pts[:, 2]) < 1e-12][:, :2]


def keyset(a):
    return set(map(tuple, np.round(a, 9) + 0.0))


n_bad = len(keyset(plane * np.array([1.0, -1.0])) ^ keyset(plane))
print(f"Mirror check (y -> -y) on {len(plane)} nodes: "
      f"{n_bad} unmatched nodes (must be 0)")
print(f"Requested first cell height {args.yfirst:.2e} m; "
      f"progression gives {h1:.2e} m over {N_NORM} normal cells "
      f"(growth {GROWTH:.4f})")
print(f"Cells: C-blocks {2 * N_AF * N_NORM}, wake blocks {2 * N_WAKE * N_NORM}, "
      f"total {2 * (N_AF + N_WAKE) * N_NORM}")

mesh_path.parent.mkdir(parents=True, exist_ok=True)
gmsh.write(str(mesh_path))
gmsh.finalize()
print(f"\nWrote {mesh_path}")
