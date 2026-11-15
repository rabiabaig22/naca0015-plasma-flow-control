#!/bin/bash
base=$HOME/OpenFOAM/naca0015-baseline
src=$base/naca0015_cgrid_case
cd $base/mesh
python3 build_cgrid_2d.py --refine 0.7 | grep -E "Hexahedra|Mirror|Cells:"
python3 build_cgrid_2d.py --refine 1.5 | grep -E "Hexahedra|Mirror|Cells:"
python3 build_cgrid_2d.py --refine 1.0 --yfirst 1.5e-5 --out $base/mesh/naca0015_cgrid_r1p00_y15.msh | grep -E "Hexahedra|Mirror|Cells:"
mkdir -p $base/meshstudy
rm -f $base/meshstudy/cases.txt
for m in "r0p70:naca0015_cgrid_r0p70.msh" "r1p50:naca0015_cgrid_r1p50.msh" "y15:naca0015_cgrid_r1p00_y15.msh"; do
  name=${m%%:*}; msh=${m##*:}
  for a in 0 4 12; do
    d=$base/meshstudy/${name}_a$a
    rm -rf $d; mkdir -p $d
    cp -r $src/0 $src/system $src/constant $d/
    rm -rf $d/constant/polyMesh
    ( cd $d
      gmshToFoam $base/mesh/$msh > log.gmshToFoam 2>&1
      python3 - <<'PY'
import re
f = "constant/polyMesh/boundary"
s = open(f).read()
for n, t in (("front", "empty"), ("back", "empty"), ("airfoil", "wall")):
    s = re.compile(r"(\n\s*" + n + r"\s*\{[^}]*?)type\s+\w+;", re.S).sub(lambda m: m.group(1) + "type " + t + ";", s, count=1)
open(f, "w").write(s)
PY
      checkMesh > log.checkMesh 2>&1
      read ux uy lx ly dx dy < <(python3 -c "
import math
a=math.radians($a)
print(15*math.cos(a),15*math.sin(a),-math.sin(a),math.cos(a),math.cos(a),math.sin(a))")
      foamDictionary 0/U -entry internalField -set "uniform ($ux $uy 0)" > /dev/null
      for p in inlet outlet farfield_top farfield_bottom; do
        foamDictionary 0/U -entry boundaryField.$p.freestreamValue -set "uniform ($ux $uy 0)" > /dev/null
      done
      foamDictionary system/controlDict -entry functions.forceCoeffs.liftDir -set "($lx $ly 0)" > /dev/null
      foamDictionary system/controlDict -entry functions.forceCoeffs.dragDir -set "($dx $dy 0)" > /dev/null
      foamDictionary system/controlDict -entry endTime -set 4000 > /dev/null
    )
    echo $d >> $base/meshstudy/cases.txt
  done
done
echo "--- checkMesh summary (each line should say Mesh OK) ---"
for f in $base/meshstudy/*/log.checkMesh; do
  echo -n "$(basename $(dirname $f)): "; grep -E "Mesh OK|Failed" $f | head -n 1
done
cat $base/meshstudy/cases.txt | xargs -P 6 -I{} sh -c 'cd {} && simpleFoam > log.simpleFoam 2>&1'
echo "MESH STUDY RUNS FINISHED"
