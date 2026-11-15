#!/bin/bash
base=$HOME/OpenFOAM/naca0015-baseline
cd $base/mesh && python3 build_cgrid_2d.py --refine 2.0 | grep -E "Hexahedra|Cells:"
for a in 0 4; do
  d=$base/schemestudy/r2p00_a$a
  rm -rf $d; mkdir -p $d
  cp -r $base/schemestudy/r1p50_a$a/{0,system,constant} $d/
  rm -rf $d/constant/polyMesh
  foamDictionary $d/system/controlDict -entry endTime -set 5000 > /dev/null
  ( cd $d && gmshToFoam $base/mesh/naca0015_cgrid_r2p00.msh > log.gmshToFoam 2>&1
    python3 - <<'PY'
import re
f = "constant/polyMesh/boundary"
s = open(f).read()
for n, t in (("front", "empty"), ("back", "empty"), ("airfoil", "wall")):
    s = re.compile(r"(\n\s*" + n + r"\s*\{[^}]*?)type\s+\w+;", re.S).sub(lambda m: m.group(1) + "type " + t + ";", s, count=1)
open(f, "w").write(s)
PY
    checkMesh > log.checkMesh 2>&1; grep -E "cells:|Mesh OK|Failed" log.checkMesh )
done
for a in 0 4; do ( cd $base/schemestudy/r2p00_a$a && simpleFoam > log.simpleFoam 2>&1 & ); done
