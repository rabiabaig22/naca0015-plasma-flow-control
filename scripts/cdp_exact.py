import sys, re
CH = 0.15; U = 15.0
bins = [0, .02, .05, .10, .20, .50, 1.0001]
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
    out = []; zs = []
    for f in F:
        v = [tuple(map(float, P[int(i)].split())) for i in f.split()]
        sx = sum(0.5*(v[k][1]*v[(k+1)%len(v)][2] - v[k][2]*v[(k+1)%len(v)][1]) for k in range(len(v)))
        out.append((sum(p[0] for p in v)/len(v), sum(p[1] for p in v)/len(v), sx))
        zs += [p[2] for p in v]
    return out, max(zs) - min(zs)
for case in sys.argv[1:]:
    fc, span = faces(case)
    raw = []
    for l in open(f"{case}/postProcessing/sampleAirfoil/4000/p_airfoilPatch.raw"):
        v = re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", l)
        if len(v) == 4 and not l.lstrip().startswith("#"): raw.append(tuple(map(float, v)))
    assert len(raw) == len(fc), (len(raw), len(fc))
    Q = 0.5*U*U*CH*span; acc = [0.0]*(len(bins)-1); worst = 0.0
    for x, y, sx in fc:
        r = min(raw, key=lambda q: (q[0]-x)**2 + (q[1]-y)**2)
        worst = max(worst, ((r[0]-x)**2 + (r[1]-y)**2)**0.5)
        xc = x/CH
        for k in range(len(acc)):
            if bins[k] <= xc < bins[k+1]: acc[k] += r[3]*sx/Q; break
    print(f"\n{case}  span={span:.4f}  Cd_p total = {sum(acc):.5f}  (worst match dist {worst:.2e} m)")
    for k in range(len(acc)):
        print(f"  x/c {bins[k]:.2f}-{min(bins[k+1],1):.2f}  Cd_p = {acc[k]:+.5f}")
