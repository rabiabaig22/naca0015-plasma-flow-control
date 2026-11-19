import sys, re, math
CH = 0.15
def clean(path):
    t = open(path).read()
    t = re.sub(r"//.*", "", t); t = re.sub(r"/\*.*?\*/", "", t, flags=re.S)
    j = t.index("}", t.index("FoamFile")); return t[j+1:]
def lst(path):
    t = clean(path); m = re.search(r"(\d+)\s*\(", t)
    return t[m.end():t.rindex(")")]
def faces_xy(case):
    b = open(f"{case}/constant/polyMesh/boundary").read()
    m = re.search(r"airfoil\s*\{(.*?)\}", b, flags=re.S)
    nF = int(re.search(r"nFaces\s+(\d+)", m.group(1)).group(1))
    sF = int(re.search(r"startFace\s+(\d+)", m.group(1)).group(1))
    F = re.findall(r"\d+\(([\d\s]+)\)", lst(f"{case}/constant/polyMesh/faces"))[sF:sF+nF]
    P = re.findall(r"\(([^()]+)\)", lst(f"{case}/constant/polyMesh/points"))
    out = []
    for f in F:
        pts = [tuple(map(float, P[int(i)].split())) for i in f.split()]
        z0 = min(p[2] for p in pts)
        a = [p for p in pts if abs(p[2]-z0) < 1e-9]
        (x1, y1, _), (x2, y2, _) = a[0], a[1]
        out.append(((x1+x2)/2, math.hypot(x2-x1, y2-y1)))
    return out
def tau(case):
    t = open(f"{case}/4000/wallShearStress").read()
    i = t.index("boundaryField"); m = re.search(r"airfoil\s*\{", t[i:])
    seg = t[i+m.end():]; seg = seg[:seg.index("}")]
    m2 = re.search(r"nonuniform\s+List<vector>\s*(\d+)\s*\(", seg)
    n = int(m2.group(1))
    v = re.findall(r"\(([^()]+)\)", seg[m2.end():])[:n]
    return [tuple(map(float, s.split())) for s in v]
def Uinf(case):
    m = re.search(r"internalField\s+uniform\s*\(\s*([-\d.e+]+)\s+([-\d.e+]+)", open(f"{case}/0/U").read())
    return math.hypot(float(m.group(1)), float(m.group(2)))
bins = [0, .02, .05, .10, .20, .50, 1.0001]
for case in sys.argv[1:]:
    fx, tv = faces_xy(case), tau(case); U = Uinf(case)
    assert len(fx) == len(tv), (len(fx), len(tv))
    acc = [0.0]*(len(bins)-1); cf = [[] for _ in acc]
    for (x, ds), t in zip(fx, tv):
        xc = x/CH
        for k in range(len(acc)):
            if bins[k] <= xc < bins[k+1]:
                acc[k] += abs(t[0])*ds/(0.5*U*U*CH)
                cf[k].append(2*math.hypot(*t)/U**2); break
    print(f"\n{case}  U={U:.3f}  friction Cd (sum |tau_x| ds) = {sum(acc):.5f}")
    for k in range(len(acc)):
        mc = sum(cf[k])/len(cf[k]) if cf[k] else float('nan')
        print(f"  x/c {bins[k]:.2f}-{min(bins[k+1],1):.2f}  Cd_f={acc[k]:.5f}  mean Cf={mc:.5f}  n={len(cf[k])}")
