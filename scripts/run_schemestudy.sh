#!/bin/bash
base=$HOME/OpenFOAM/naca0015-baseline
rm -rf $base/schemestudy; mkdir -p $base/schemestudy
rm -f $base/schemestudy/cases.txt
declare -A src
src[r0p70_a0]=meshstudy/r0p70_a0;  src[r0p70_a4]=meshstudy/r0p70_a4
src[r1p00_a0]=naca0015_cgrid_case; src[r1p00_a4]=sweep/alpha_4
src[r1p50_a0]=meshstudy/r1p50_a0;  src[r1p50_a4]=meshstudy/r1p50_a4
for k in "${!src[@]}"; do
  d=$base/schemestudy/$k
  mkdir -p $d
  cp -r $base/${src[$k]}/0 $base/${src[$k]}/constant $base/${src[$k]}/system $d/
  sed -i -E 's|(div\(phi,U\)\s+)bounded Gauss upwind;|\1bounded Gauss linearUpwind grad(U);|; s|(div\(phi,(k\|omega)\)\s+)bounded Gauss upwind;|\1bounded Gauss limitedLinear 1;|' $d/system/fvSchemes
  foamDictionary $d/system/controlDict -entry endTime -set 4000 > /dev/null
  echo $d >> $base/schemestudy/cases.txt
done
echo "--- schemes used ---"
grep -E "div\(phi," $base/schemestudy/r1p00_a0/system/fvSchemes
cat $base/schemestudy/cases.txt | xargs -P 6 -I{} sh -c 'cd {} && simpleFoam > log.simpleFoam 2>&1'
echo "SCHEME STUDY FINISHED"
