import re, sys, glob
fs = [f for f in glob.glob("VTK/**/*", recursive=True) if "airfoil" in f and f.endswith((".vtp", ".vtk"))]
print("files:", fs)
if not fs: sys.exit("no airfoil file found; run: find VTK -type f | head -20")
f = fs[0]; txt = open(f, errors="ignore").read()
if f.endswith(".vtp"):
    blk = re.search(r"<Points>(.*?)</Points>", txt, re.S).group(1)
    if 'format="ascii"' not in blk: sys.exit("points are binary, not ascii; send me the first lines of the file")
    v = list(map(float, re.search(r">([^<]*)</DataArray>", blk, re.S).group(1).split()))
else:
    L = txt.split(); i = L.index("POINTS"); n = int(L[i+1]); v = list(map(float, L[i+3:i+3+3*n]))
xs = v[0::3]
print(f"chord = {max(xs)-min(xs):.4f} m  (x {min(xs):.4f} to {max(xs):.4f})")
