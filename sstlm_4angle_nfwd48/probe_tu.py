import re, sys, numpy as np
case, t = sys.argv[1], sys.argv[2]
def internal(fn):
    s = open(fn).read(); s = s[s.index("internalField"):s.index("boundaryField")]
    body = s[s.index("(", s.index("nonuniform")):]
    if "List<vector>" in s:
        return np.array([[float(v) for v in g.split()] for g in re.findall(r"\(([^()]+)\)", body[1:])])
    return np.array([float(v) for v in re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", body)])
C = internal(f"{case}/{t}/C"); k = internal(f"{case}/{t}/k")
m = (abs(C[:,1]) < 0.02) & (C[:,0] < 0.0)
i = np.argsort(C[m,0]); x = C[m,0][i]; kk = k[m][i]
print(f"{case} t={t}: {m.sum()} cells with x<0, |y|<0.02; x range {x.min():.3f} to {x.max():.4f} m")
for j in np.linspace(0, len(x)-1, 8).astype(int):
    print(f"  x={x[j]:+.3f} m ({x[j]/0.15:+.2f}c)  k={kk[j]:.3e}  Tu={100*np.sqrt(2*kk[j]/3)/15:.3f}%")
