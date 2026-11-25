import re
import sys, glob, os, numpy as np
for case in sys.argv[1:]:
    t, cl = [], []
    for d in sorted(glob.glob(f"{case}/postProcessing/forceCoeffs/*"), key=lambda d: float(os.path.basename(d))):
        hdr = None
        for line in open(f"{d}/coefficient.dat"):
            if line.startswith("#"):
                if "Time" in line and "Cl" in line: hdr = line.lstrip("# ").split()
                continue
            p = re.findall(r"[-+]?\d+\.\d+(?:e[-+]\d{2})?", line)
            if p: t.append(float(p[0])); cl.append(float(p[hdr.index("Cl")]))
    t, cl = np.array(t), np.array(cl)
    m = t > t.max() - 2000
    x = cl[m] - cl[m].mean()
    f = np.fft.rfftfreq(len(x), d=1.0); P = np.abs(np.fft.rfft(x))**2
    k = np.argmax(P[1:]) + 1
    print(f"{case}: dominant period = {1/f[k]:.0f} iterations, Cl mean(last 1000)={cl[t>t.max()-1000].mean():.4f}, mean(1000 before)={cl[(t>t.max()-2000)&(t<=t.max()-1000)].mean():.4f}")
