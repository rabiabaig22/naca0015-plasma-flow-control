import sys
from collections import defaultdict
import numpy as np
import gmsh

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
gmsh.open(sys.argv[1])
_, c, _ = gmsh.model.mesh.getNodes()
p = np.asarray(c).reshape(-1, 3)
p = p[np.abs(p[:, 2]) < 1e-12][:, :2]

buckets = defaultdict(list)
for x, y in p:
    buckets[round(x, 6)].append(y)

dev = np.empty(len(p))
for i, (x, y) in enumerate(p):
    k = round(x, 6)
    cand = []
    for kk in (round(k - 1e-6, 6), k, round(k + 1e-6, 6)):
        cand += buckets.get(kk, [])
    dev[i] = np.min(np.abs(np.array(cand) + y)) if cand else np.inf

bad = dev > 1e-9
print(f"nodes: {len(p)}")
print(f"no node at same x: {np.isinf(dev).sum()}")
fin = dev[np.isfinite(dev)]
print(f"max y-mismatch (finite): {fin.max():.3e}")
print(f"mismatch > 1e-9: {bad.sum()}   > 1e-6: {(dev > 1e-6).sum()}   > 1e-3: {(dev > 1e-3).sum()}")
if bad.any():
    q = p[bad]
    print(f"bad nodes x range: {q[:,0].min():.4f} .. {q[:,0].max():.4f}")
    print(f"bad nodes y range: {q[:,1].min():.4f} .. {q[:,1].max():.4f}")
    print(f"bad in x<0: {(q[:,0] < 0).sum()}   0<=x<=0.15: {((q[:,0] >= 0) & (q[:,0] <= 0.15)).sum()}   x>0.15: {(q[:,0] > 0.15).sum()}")
    print(f"bad with y>0: {(q[:,1] > 0).sum()}   y<0: {(q[:,1] < 0).sum()}")
gmsh.finalize()
