#!/bin/bash
base=$HOME/OpenFOAM/naca0015-baseline
cd $base/mesh
declare -A opt
opt[kaf3]="--kaf 3"; opt[kaf4]="--kaf 4"; opt[bump006]="--bump 0.06"; opt[bump025]="--bump 0.25"
mkdir -p $base/oneatatime2; rm -f $base/oneatatime2/cases.txt
for v in kaf3 kaf4 bump006 bump025; do
  python3 build_cgrid_2d.py ${opt[$v]} --out $base/mesh/oat_$v.msh | grep -E "Hexahedra|Cells:"
  for a in 0 4; do
    d=$base/oneatatime2/${v}_a$a
    rm -rf $d; mkdir -p $d
    cp -r $base/schemestudy/r1p00_a$a/{0,system,constant} $d/
    rm -rf $d/constant/polyMesh
    ( cd $d
      gmshToFoam $base/mesh/oat_$v.msh > log.gmshToFoam 2>&1
      python3 - <<'PY'
import re
f = "constant/polyMesh/boundary"
s = open(f).read()
for n, t in (("front", "empty"), ("back", "empty"), ("airfoil", "wall")):
    s = re.compile(r"(\n\s*" + n + r"\s*\{[^}]*?)type\s+\w+;", re.S).sub(lambda m: m.group(1) + "type " + t + ";", s, count=1)
open(f, "w").write(s)
PY
      checkMesh > log.checkMesh 2>&1
      echo -n "$v a$a: "; grep -E "Mesh OK|Failed" log.checkMesh | head -n 1
      foamDictionary system/controlDict -entry endTime -set 4000 > /dev/null )
    echo $d >> $base/oneatatime2/cases.txt
  done
done
cat $base/oneatatime2/cases.txt | xargs -P 8 -I{} sh -c 'cd {} && simpleFoam > log.simpleFoam 2>&1'
echo "ROUND 2 FINISHED"
