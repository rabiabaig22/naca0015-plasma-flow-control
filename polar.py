import re, glob, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(case):
    rows = []
    for d in glob.glob(f"{case}/postProcessing/forceCoeffs/*"):
        for line in open(os.path.join(d, "coefficient.dat")):
            if line.startswith("#"): continue
            p = re.findall(r"[-+]?\d+\.\d+(?:e[-+]\d{2})?", line.split(None, 1)[1])
            t = line.split()[0]
            if len(p) >= 5: rows.append([float(t)] + [float(x) for x in p])
    a = np.array(rows)
    _, i = np.unique(a[::-1, 0], return_index=True)
    a = a[::-1][i][::-1]
    return a[np.argsort(a[:, 0])]

def stats(case, urans):
    a = load(case); t = a[:, 0]
    w = 0.2 if urans else 500
    m = t > t.max() - w
    cd, cl = a[m, 1], a[m, 4]
    note = ""
    end_t = 0.399
    cd_path = f"{case}/system/controlDict"
    try:
        m_end = re.search(r"\bendTime\s+([0-9.eE+-]+)\s*;", open(cd_path).read())
        if m_end:
            end_t = float(m_end.group(1))
    except OSError:
        pass
    if urans and t.max() < 0.995 * end_t: note = "INCOMPLETE"
    return t.max(), cl.mean(), cl.min(), cl.max(), cd.mean(), note

B = "sstlm_4angle_nfwd48/"
S = "alpha_sweep_nfwd48/nfwd48_a"
sst = {al: (f"{S}{al:02d}", False) for al in (0, 4, 8, 10, 12, 14, 16)}
lm = [(0, B+"sstlm_a00_relax", False), (4, B+"sstlm_a04_relax", False), (8, B+"sstlm_a08_relax", False), (8, B+"sstlm_a08_urans", True),
      (10, B+"sstlm_a10_relax", False), (12, B+"sstlm_a12_relax", False), (12, B+"sstlm_a12_urans", True),
      (14, B+"sstlm_a14_relax", False), (14, B+"sstlm_a14_urans", True)]

nf = np.loadtxt("neuralfoil_polar.csv", delimiter=",", skiprows=1)
nf = nf[nf[:, 0] == 1.5e5]
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(nf[:, 1], nf[:, 2], "k--", label="NeuralFoil Re=1.5e5")

print("SST (steady)\n alpha   t_end   Cl_mean  Cl_min  Cl_max  Cd_mean")
xs, ys = [], []
for al, (c, u) in sorted(sst.items()):
    te, m, lo, hi, cd, note = stats(c, u)
    print(f" {al:4d} {te:8.1f}  {m:7.4f} {lo:7.4f} {hi:7.4f}  {cd:.5f}"); xs.append(al); ys.append(m)
ax.plot(xs, ys, "o-", label="SST")

print("\nSST-LM\n alpha  type    t_end   Cl_mean  Cl_min  Cl_max  Cd_mean")
best = {}
for al, c, u in lm:
    if not os.path.isdir(c): print(f" {al:4d}  missing {c}"); continue
    te, m, lo, hi, cd, note = stats(c, u)
    print(f" {al:4d}  {'URANS' if u else 'steady':6s} {te:8.3f}  {m:7.4f} {lo:7.4f} {hi:7.4f}  {cd:.5f} {note}")
    if not note and (al not in best or u): best[al] = m
a2 = sorted(best); ax.plot(a2, [best[k] for k in a2], "s-", label="SST-LM (URANS where complete)")
ax.set_xlabel("alpha [deg]"); ax.set_ylabel("Cl"); ax.legend(); ax.grid(alpha=.3)
plt.savefig("polar_cl.png", dpi=150)
