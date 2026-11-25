import re
import sys, glob, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(case):
    dirs = sorted(glob.glob(f"{case}/postProcessing/forceCoeffs/*"), key=lambda d: float(os.path.basename(d)))
    rows = []
    for d in dirs:
        f = os.path.join(d, "coefficient.dat")
        hdr = None
        for line in open(f):
            if line.startswith("#"):
                if "Time" in line and "Cl" in line: hdr = line.lstrip("# ").split()
                continue
            p = re.findall(r"[-+]?\d+\.\d+(?:e[-+]\d{2})?", line)
            if p: rows.append([float(x) for x in p])
    a = np.array([r for r in rows])
    # keep latest data when time repeats (restarts)
    _, idx = np.unique(a[::-1, 0], return_index=True)
    a = a[::-1][idx][::-1]
    return a[np.argsort(a[:, 0])], hdr

N = 1000
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
for case in sys.argv[1:]:
    a, hdr = load(case)
    iCd, iCl = hdr.index("Cd"), hdr.index("Cl")
    t, cd, cl = a[:, 0], a[:, iCd], a[:, iCl]
    m = t > t.max() - N
    print(f"{case}: last {N} its  Cl mean={cl[m].mean():.4f} min={cl[m].min():.4f} max={cl[m].max():.4f} std={cl[m].std():.4f}")
    print(f"{' '*len(case)}  Cd mean={cd[m].mean():.4f} min={cd[m].min():.4f} max={cd[m].max():.4f} std={cd[m].std():.4f}")
    ax[0].plot(t, cl, label=case); ax[1].plot(t, cd, label=case)
ax[0].set_ylabel("Cl"); ax[1].set_ylabel("Cd"); ax[1].set_xlabel("iteration"); ax[0].legend()
plt.savefig("coeffs.png", dpi=150)
