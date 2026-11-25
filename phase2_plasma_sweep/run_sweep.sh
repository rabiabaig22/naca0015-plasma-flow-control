#!/usr/bin/env bash
set -euo pipefail
NP=${1:-8}
for d in baseline_a*/ plasma_a*/; do
  [ -d "$d" ] || continue
  if [ -f "$d/DONE" ]; then
    echo "[SKIP] $d already completed"
    continue
  fi
  echo "[RUN] $d on $NP cores..."
  (
    cd "$d"
    sed -i "s/numberOfSubdomains.*/numberOfSubdomains $NP;/" system/decomposeParDict
    topoSet > log.topoSet 2>&1
    decomposePar -force > log.decomposePar 2>&1
    mpirun -np "$NP" pimpleFoam -parallel > log.pimpleFoam 2>&1
    touch DONE
  )
done
