#!/usr/bin/env bash
set -euo pipefail
NP=${1:-8}

# Priority order:
#   1. Apples-to-apples 16-deg baseline (V_app = 0 V)
#   2. Active plasma cases (8 kV, 10 kV, 12 kV where E0 > Eb)
#   3. Zero-force threshold cases (6 kV where E0 == Eb) last
CASES=(
  baseline_a*/
  plasma_a*_v08_*/
  plasma_a*_v10_*/
  plasma_a*_v12_*/
  plasma_a*_v06_*/
)

for d in "${CASES[@]}"; do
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
