import re, sys, numpy as np
case, a = sys.argv[1], float(sys.argv[2]); times = sys.argv[3:]
def patch(fn):
    s = open(fn).read(); s = s[s.index("boundaryField"):]
    m = re.search(r"airfoil\s*\{.*?nonuniform\s+List<vector>\s+\d+\s*\((.*?)\)\s*;", s, re.S)
    return np.array([[float(v) for v in g.split()] for g in re.findall(r"\(([^()]+)\)", m.group(1))])
al = np.radians(a); tf = np.array([np.cos(al), np.sin(al), 0])
xg = np.linspace(0.02, 0.98, 481); prof = []
def zc(x, c):
    k = np.flatnonzero(np.diff(np.sign(c)) != 0)
    return [(x[i] - c[i]*(x[i+1]-x[i])/(c[i+1]-c[i]), c[i] > 0) for i in k]  # (x, was_positive)
for t in times:
    tau = patch(f"{case}/{t}/wallShearStress"); C = patch(f"{case}/{t}/C")
    cf = -(tau @ tf) / (0.5 * 15**2)
    x = (C[:,0]-C[:,0].min())/(C[:,0].max()-C[:,0].min())
    up = C[:,1] >= 0.5*(C[:,1].max()+C[:,1].min())
    i = np.argsort(x[up]); xs, cs = x[up][i], cf[up][i]
    c = np.interp(xg, xs, cs); prof.append(c)
    z = zc(xg, c); sep = [v for v, p in z if p and v < 0.6]; rea = [v for v, p in z if not p and v < 0.9]
    print(f"t={t}  separation x/c={sep[0]:.3f}" if sep else f"t={t}  no separation", 
          f" reattachment x/c={rea[-1]:.3f}" if rea else " no reattachment", f" min Cf={c.min():+.5f}")
m = np.mean(prof, axis=0); sd = np.std(prof, axis=0)
z = zc(xg, m); sep = [v for v, p in z if p and v < 0.6]; rea = [v for v, p in z if not p and v < 0.9]
print(f"MEAN of {len(times)} snapshots: separation {sep[0]:.3f}  reattachment {rea[-1]:.3f}  length {rea[-1]-sep[0]:.3f}c  min mean Cf {m.min():+.5f} at x/c {xg[m.argmin()]:.3f}")
np.savetxt(f"{case}_cf_mean.csv", np.c_[xg, m, sd], header="x/c meanCf stdCf", fmt="%.5f")
