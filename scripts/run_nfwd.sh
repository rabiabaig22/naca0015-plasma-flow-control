#!/bin/bash
set -e
cd ~/OpenFOAM/naca0015-baseline
for n in 32 48 64; do
  c=nfwd_study/nfwd${n}_a0
  rm -rf $c; cp -r schemestudy/r1p00_a0 $c
  rm -rf $c/[1-9]* $c/constant/polyMesh $c/postProcessing $c/log.*
  gmshToFoam mesh/naca0015_cgrid_r1p00_nfwd${n}.msh -case $c > $c/log.gmshToFoam 2>&1
  python3 - $c/constant/polyMesh/boundary << 'PY'
import re, sys
from pathlib import Path
p = Path(sys.argv[1]); t = p.read_text()
for n_, ty in (("front","empty"),("back","empty"),("airfoil","wall")):
    t = re.sub(rf"(\b{n_}\s*\{{[^}}]*?\btype\s+)[^\s;]+(\s*;)", rf"\g<1>{ty}\g<2>", t, flags=re.DOTALL)
p.write_text(t)
PY
  checkMesh -case $c > $c/log.checkMesh 2>&1
  simpleFoam -case $c > $c/log.simpleFoam 2>&1
  echo "done $c" >> nfwd.log
done
