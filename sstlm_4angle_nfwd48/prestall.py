import glob, os, re
import numpy as np
num = re.compile(r"[-+]?\d+\.\d+(?:e[-+]\d{2})?")
cases = {0:'sstlm_a00_relax', 4:'sstlm_a04_relax', 8:'sstlm_a08_relax',
         10:'sstlm_a10_relax', 12:'sstlm_a12_relax', 14:'sstlm_a14_relax'}
W = 500
print(f"{'AoA':>4} {'Cl mean':>8} {'Cl min':>8} {'Cl max':>8} {'Cd mean':>9} {'n':>6}")
res = {}
for a, c in cases.items():
    dirs = sorted(glob.glob(f"{c}/postProcessing/forceCoeffs/*"), key=lambda d: float(os.path.basename(d)))
    data = {}
    for d in dirs:
        for line in open(f"{d}/coefficient.dat"):
            if line.startswith('#') or not line.strip(): continue
            tok = line.split(None, 1)
            v = num.findall(tok[1]) if len(tok) > 1 else []
            if len(v) >= 4: data[float(tok[0])] = (float(v[0]), float(v[3]))   # Cd, Cl
    if not data: print(f"{a:>4} no data"); continue
    t = sorted(data); cd = np.array([data[k][0] for k in t]); cl = np.array([data[k][1] for k in t])
    w = min(W, len(t))
    res[a] = cl[-w:].mean()
    print(f"{a:>4} {cl[-w:].mean():8.4f} {cl[-w:].min():8.4f} {cl[-w:].max():8.4f} {cd[-w:].mean():9.5f} {len(t):6d}")
pre = [a for a in (0, 4, 8) if a in res]
if len(pre) >= 2:
    s = np.polyfit(pre, [res[a] for a in pre], 1)
    print(f"Cl slope over {pre}: {s[0]:.4f} per deg, intercept {s[1]:.4f}")
