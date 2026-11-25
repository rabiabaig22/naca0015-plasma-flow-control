import re, sys, numpy as np
case, a = sys.argv[1], float(sys.argv[2]); times = sys.argv[3:]
def patch(fn):
    s = open(fn).read(); s = s[s.index("boundaryField"):]
    m = re.search(r"airfoil\s*\{.*?nonuniform\s+List<vector>\s+\d+\s*\((.*?)\)\s*;", s, re.S)
    return np.array([[float(v) for v in g.split()] for g in re.findall(r"\(([^()]+)\)", m.group(1))])
al = np.radians(a); tf = np.array([np.cos(al), np.sin(al), 0])
xg = np.linspace(0.02, 0.98, 481); prof = []
for t in times:
    tau = patch(f"{case}/{t}/wallShearStress"); C = patch(f"{case}/{t}/C")
    cf = -(tau @ tf) / (0.5 * 15**2)
    x = (C[:,0]-C[:,0].min())/(C[:,0].max()-C[:,0].min())
    up = C[:,1] >= 0.5*(C[:,1].max()+C[:,1].min())
    i = np.argsort(x[up]); prof.append(np.interp(xg, x[up][i], cf[up][i]))
m = np.mean(prof, axis=0); sd = np.std(prof, axis=0)
print(f"{case}: mean of {len(times)} snapshots ({times[0]}..{times[-1]})")
for k in np.flatnonzero(np.diff(np.sign(m)) != 0):
    x0 = xg[k] - m[k]*(xg[k+1]-xg[k])/(m[k+1]-m[k])
    print(f"  mean-Cf zero crossing x/c={x0:.3f}  ({'separation' if m[k] > 0 else 'reattachment'})")
for s in (0.02,0.05,0.08,0.10,0.15,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90):
    j = np.argmin(abs(xg-s)); print(f"  x/c {s:.2f}  mean Cf {m[j]:+.5f}  std {sd[j]:.5f}")
np.savetxt(f"{case}_cf_mean2.csv", np.c_[xg, m, sd], header="x/c meanCf stdCf", fmt="%.5f")
