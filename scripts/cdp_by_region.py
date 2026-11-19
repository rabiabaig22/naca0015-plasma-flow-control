import sys, re
CH = 0.15; U = 15.0
def clean(path):
    t = open(path).read()
    t = re.sub(r"//.*", "", t); t = re.sub(r"/\*.*?\*/", "", t, flags=re.S)
    j = t.index("}", t.index("FoamFile")); return t[j+1:]
def lst(path):
    t = clean(path); m = re.search(r"(\d+)\s*\(", t)
    return t[m.end():t.rindex(")")]
def faces(case):
    b = open(f"{case}/constant/polyMesh/boundary").read()
    m = re.search(r"airfoil\s*\{(.*?)\}", b, flags=re.S)
    nF = int(re.search(r"nFaces\s+(\d+)", m.group(1)).group(1))
    sF = int(re.search(r"startFace\s+(\d+)", m.group(1)).group(1))
    F = re.findall(r"\d+\(([\d\s]+)\)", lst(f"{case}/constant/polyMesh/faces"))[sF:sF+nF]
    P = re.findall(r"\(([^()]+)\)", lst(f"{case}/constant/polyMesh/points"))
    out = []
    for f in F:
        v = [tuple(map(float, P[int(i)].split())) for i in f.split()]
        sx = 0.0                       # x-component of area vector (Newell)
        for k in range(len(v)):
            a, b2 = v[k], v[(k+1) % len(v)]
            sx += 0.5 * (a[1]*b2[2] - a[2]*b2[1])
        xc = sum(p[0] for p in v) / len(v)
        out.append((xc, sx))
    return out
def pfield(case):
    t = open(f"{case}/4000/p").read()
    i = t.index("boundaryField"); m = re.search(r"airfoil\s*\{", t[i:])
    seg = t[i+m.end():]; seg = seg[:seg.index("}")]
    m2 = re.search(r"nonuniform\s+List<scalar>\s*(\d+)\s*\(", seg)
    n = int(m2.group(1))
    return [float(x) for x in seg[m2.end():].replace(")", " ").split()[:n]]
bins = [0, .02, .05, .10, .20, .50, 1.0001]
for case in sys.argv[1:]:
    fx, p = faces(case), pfield(case)
    assert len(fx) == len(p), (len(fx), len(p))
    A = CH * 0.002; q = 0.5 * U * U * A
    acc = [0.0]*(len(bins)-1)
    for (x, sx), pp in zip(fx, p):
        xc = x / CH
        for k in range(len(acc)):
            if bins[k] <= xc < bins[k+1]:
                acc[k] += pp * sx / q; break
    print(f"\n{case}  Cd_p total = {sum(acc):.5f}")
    for k in range(len(acc)):
        print(f"  x/c {bins[k]:.2f}-{min(bins[k+1],1):.2f}  Cd_p = {acc[k]:+.5f}")
