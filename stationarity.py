import re, glob, sys, numpy as np
case = sys.argv[1]
rows = []
for f in glob.glob(f"{case}/postProcessing/forceCoeffs/*/coefficient.dat"):
    for l in open(f):
        if l.startswith("#"): continue
        p = re.findall(r"[-+]?\d+\.\d+(?:e[-+]\d{2})?", l.split(None, 1)[1])
        if len(p) >= 4: rows.append((float(l.split()[0]), float(p[3]), float(p[0])))
a = np.array(sorted(rows)); t1 = a[:, 0].max(); n = 3
for i in range(n):
    lo, hi = t1*(i+1)/(n+1), t1*(i+2)/(n+1)
    m = (a[:, 0] > lo) & (a[:, 0] <= hi)
    print(f"{lo:.3f}-{hi:.3f} s  Cl={a[m,1].mean():.4f}  Cd={a[m,2].mean():.5f}")
