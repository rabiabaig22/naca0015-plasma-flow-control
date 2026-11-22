#!/bin/bash
# usage: scripts/run_mesh_check_a08.sh r1p50_nfwd72     (or r2p00_nfwd96)
set -e
cd ~/OpenFOAM/naca0015-baseline
m=$1
src=sstlm_4angle_nfwd48/sstlm_a08_relax
c=mesh_check_sstlm/a08_$m
mkdir -p mesh_check_sstlm
rm -rf $c; cp -r $src $c
rm -rf $c/[1-9]* $c/constant/polyMesh $c/constant/polyMesh_previous_import $c/postProcessing $c/log.*
gmshToFoam mesh/naca0015_cgrid_$m.msh -case $c > $c/log.gmshToFoam 2>&1
python3 - $c/constant/polyMesh/boundary << 'PY'
import re, sys
from pathlib import Path
p = Path(sys.argv[1]); t = p.read_text()
for n_, ty in (("front","empty"),("back","empty"),("airfoil","wall")):
    t = re.sub(rf"(\b{n_}\s*\{{[^}}]*?\btype\s+)[^\s;]+(\s*;)", rf"\g<1>{ty}\g<2>", t, flags=re.DOTALL)
p.write_text(t)
PY
checkMesh -case $c > $c/log.checkMesh 2>&1
mapFields $src -consistent -sourceTime latestTime -case $c > $c/log.mapFields 2>&1
sed -i 's/^startFrom .*/startFrom       startTime;/; s/^endTime .*/endTime         3000;/' $c/system/controlDict
(cd $c && simpleFoam > log.simpleFoam 2>&1)
echo "done $c" >> mesh_check_sstlm/done.log
