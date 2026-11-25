import re, sys, numpy as np
case, a = sys.argv[1], float(sys.argv[2])
import os; t = sys.argv[3] if len(sys.argv)>3 else max((d for d in os.listdir(case) if d.isdigit()), key=int)
def patch(fn):
    s = open(fn).read(); s = s[s.index("boundaryField"):]
    m = re.search(r"airfoil\s*\{.*?nonuniform\s+List<vector>\s+\d+\s*\((.*?)\)\s*;", s, re.S)
    return np.array([[float(v) for v in g.split()] for g in re.findall(r"\(([^()]+)\)", m.group(1))])
tau = patch(f"{case}/{t}/wallShearStress"); C = patch(f"{case}/{t}/C")
al = np.radians(a); tf = np.array([np.cos(al), np.sin(al), 0])
cf = -(tau @ tf) / (0.5 * 15**2)          # sign flipped: OpenFOAM stress opposes the flow
x = (C[:,0]-C[:,0].min())/(C[:,0].max()-C[:,0].min())
up = C[:,1] >= 0.5*(C[:,1].max()+C[:,1].min())
i = np.argsort(x[up]); xs, cs = x[up][i], cf[up][i]
print(f"{case}: suction side, {len(xs)} faces")
for j in range(0, len(xs), 8): print(f"  x/c {xs[j]:.3f}  Cf {cs[j]:+.5f}")
k = np.flatnonzero(np.diff(np.sign(cs[xs > 0.02])) != 0)
print("  sign changes at x/c =", [round(float(v), 3) for v in xs[xs > 0.02][k]])
