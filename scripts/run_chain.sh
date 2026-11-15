#!/bin/bash
base=$HOME/OpenFOAM/naca0015-baseline
prev=$base/sweep/alpha_12
for a in 13 14 15 16; do
  d=$base/sweep_chain/alpha_$a
  rm -rf $d; mkdir -p $d
  cp -r $prev/constant $prev/system $d/
  last=$(cd $prev && foamListTimes -latestTime)
  mkdir $d/0
  cp $prev/$last/{U,p,k,omega,nut,phi} $d/0/
  cd $d
  read ux uy lx ly dx dy < <(python3 -c "
import math
a=math.radians($a)
print(15*math.cos(a),15*math.sin(a),-math.sin(a),math.cos(a),math.cos(a),math.sin(a))")
  for p in inlet outlet farfield_top farfield_bottom; do
    foamDictionary 0/U -entry boundaryField.$p.freestreamValue -set "uniform ($ux $uy 0)" > /dev/null
  done
  foamDictionary system/controlDict -entry functions.forceCoeffs.liftDir -set "($lx $ly 0)" > /dev/null
  foamDictionary system/controlDict -entry functions.forceCoeffs.dragDir -set "($dx $dy 0)" > /dev/null
  simpleFoam > log.simpleFoam 2>&1
  prev=$d
done
