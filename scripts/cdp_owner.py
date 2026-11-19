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
for case in sys.argv[1:]:
    pm = f"{case}/constant/polyMesh"
    b = open(f"{pm}/boundary").read()
    m = re.search(r"airfoil\s*\{(.*?)\}", b, flags=re.S)
    nF = int(re.search(r"nFaces\s+(\d+)", m.group(1)).group(1))
    sF = int(re.search(r"startFace\s+(\d+)", m.group(1)).group(1))
    F = re.findall(r"\d+\(([\d\s]+)\)", lst(f"{pm}/faces"))[sF:sF+nF]
    P = re.findall(r"\(([^()]+)\)", lst(f"{pm}/points"))
    own = [int(x) for x in lst(f"{pm}/owner").split()][sF:sF+nF]
    t = open(f"{case}/4000/p").read()
    m2 = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*(\d+)\s*\(", t)
    n = int(m2.group(1))
    pc = [float(x) for x in t[m2.end():].split(")")[0].split()][:n]
    acc = [0.0]*(len(bins)-1); zs = []; tot = 0.0; rows = []
    for f, o in zip(F, own):
        v = [tuple(map(float, P[int(i)].split())) for i in f.split()]
        sx = sum(0.5*(v[k][1]*v[(k+1)%len(v)][2] - v[k][2]*v[(k+1)%len(v)][1]) for k in range(len(v)))
        rows.append((sum(p[0] for p in v)/len(v), pc[o]*sx)); zs += [p[2] for p in v]
    span = max(zs) - min(zs); Q = 0.5*U*U*CH*span
    for x, fx in rows:
        for k in range(len(acc)):
            if bins[k] <= x/CH < bins[k+1]: acc[k] += fx/Q; break
    print(f"\n{case}  span={span:.4f}  Cd_p total = {sum(acc):.5f}")
    for k in range(len(acc)):
        print(f"  x/c {bins[k]:.2f}-{min(bins[k+1],1):.2f}  Cd_p = {acc[k]:+.5f}")
