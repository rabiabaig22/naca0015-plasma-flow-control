#!/bin/bash
a=$1
base=$HOME/OpenFOAM/naca0015-baseline
src=$base/naca0015_cgrid_case
d=$base/sweep/alpha_$a
rm -rf $d; mkdir -p $d
cp -r $src/0 $src/constant $src/system $d/
cd $d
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
simpleFoam > log.simpleFoam 2>&1
