#!/usr/bin/env bash
set +eu
source /usr/lib/openfoam/openfoam*/etc/bashrc 2>/dev/null || source ~/OpenFOAM/OpenFOAM-*/etc/bashrc 2>/dev/null || true
set -euo pipefail

NP=${1:-8}

tune_case() {
  local d="$1"
  python3 - "$d" << 'PY'
import re, sys
from pathlib import Path

case_dir = Path(sys.argv[1])
cd_path = case_dir / "system/controlDict"
fvs_path = case_dir / "system/fvSolution"

cd = cd_path.read_text(encoding="utf-8")
cd = re.sub(r"(maxCo\s+)[0-9.eE+-]+;", r"\g<1>2.2;", cd)
cd_path.write_text(cd, encoding="utf-8")

fvs = fvs_path.read_text(encoding="utf-8")
fvs = re.sub(r"(tolerance\s+)1e-7;", r"\g<1>1e-6;", fvs)
fvs = re.sub(r"(tolerance\s+)1e-8;", r"\g<1>1e-6;", fvs)
fvs = re.sub(r"(nOuterCorrectors\s+)\d+;", r"\g<1>3;", fvs)
fvs = re.sub(r"(nCorrectors\s+)\d+;", r"\g<1>2;", fvs)

if "residualControl" not in fvs:
    rc_block = '''    residualControl
    {
        p
        {
            tolerance       1e-4;
            relTol          0;
        }
        U
        {
            tolerance       1e-5;
            relTol          0;
        }
        "(k|omega)"
        {
            tolerance       1e-5;
            relTol          0;
        }
    }
'''
    fvs = re.sub(r"(PIMPLE\s*\{\s*)", lambda m: m.group(1) + "\n" + rc_block, fvs, count=1)

fvs_path.write_text(fvs, encoding="utf-8")
PY
}

run_one() {
  local d="$1"
  [ -d "$d" ] || return 0
  if [ -f "$d/DONE" ]; then
    echo "[SKIP] $d already completed"
    return 0
  fi
  echo "[RUN] $d on $NP cores (PIMPLE maxCo=2.2)..."
  (
    cd "$d"
    tune_case "."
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
