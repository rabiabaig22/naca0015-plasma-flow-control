import sys, re, math
def read_list(path):
    t = open(path).read()
    t = re.sub(r"//.*", "", t)
    t = re.sub(r"/\*.*?\*/", "", t, flags=re.S)
    i = t.index("FoamFile"); j = t.index("}", i); t = t[j+1:]
    m = re.search(r"(\d+)\s*\(", t)
    return t[m.end():t.rindex(")")], int(m.group(1))
def airfoil_points(case):
    b = open(f"{case}/constant/polyMesh/boundary").read()
    m = re.search(r"airfoil\s*\{(.*?)\}", b, flags=re.S)
    nF = int(re.search(r"nFaces\s+(\d+)", m.group(1)).group(1))
    sF = int(re.search(r"startFace\s+(\d+)", m.group(1)).group(1))
    body, nfaces = read_list(f"{case}/constant/polyMesh/faces")
    faces = re.findall(r"\d+\(([\d\s]+)\)", body)[sF:sF+nF]
    ids = {int(x) for f in faces for x in f.split()}
    body, _ = read_list(f"{case}/constant/polyMesh/points")
    P = re.findall(r"\(([^()]+)\)", body)
    return [tuple(map(float, P[i].split())) for i in sorted(ids)]
for case in sys.argv[1:]:
    p = airfoil_points(case); z0 = min(q[2] for q in p)
    up = sorted((q[0], q[1]) for q in p if abs(q[2]-z0) < 1e-9 and q[1] >= 0)
    c = up[-1][0] - up[0][0]
    ds = [math.hypot(b[0]-a[0], b[1]-a[1])/c for a, b in zip(up, up[1:])]
    k = max(range(len(ds)), key=lambda i: ds[i])
    print(f"{case}: n_up={len(up)}  chord={c:.4f}")
    print("  LE first 3 ds/c:", [f"{x:.5f}" for x in ds[:3]])
    print("  TE last 3 ds/c: ", [f"{x:.5f}" for x in ds[-3:]])
    print(f"  max ds/c = {ds[k]:.5f} at x/c = {up[k][0]/c:.3f}")
