#!/usr/bin/env bash
set -euo pipefail
NP=${1:-8}
run_one() {
  local d="$1"
  [ -d "$d" ] || return 0
  if [ -f "$d/DONE" ]; then
    echo "[SKIP] $d already completed"
    return 0
  fi
  echo "[RUN] $d on $NP cores..."
  (
    cd "$d"
    sed -i "s/numberOfSubdomains.*/numberOfSubdomains $NP;/" system/decomposeParDict
    topoSet > log.topoSet 2>&1
    decomposePar -force > log.decomposePar 2>&1
    mpirun -np "$NP" pimpleFoam -parallel > log.pimpleFoam 2>&1
    rm -rf processor*
    touch DONE
  )
}
for d in baseline_a*_v00/; do run_one "$d"; done
for v in v15 v13 v11 v09 v07; do
  for d in plasma_a*_${v}_*/; do run_one "$d"; done
done
