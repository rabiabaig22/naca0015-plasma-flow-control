#!/bin/bash
set -euo pipefail
cd ~/OpenFOAM/naca0015-baseline

TEMPLATE="nfwd_study/nfwd48_a0"
OUTDIR="alpha_sweep_nfwd48"
ALPHAS=(0 2 4 6 8 10 12 14 16)

if [ ! -d "$TEMPLATE/constant/polyMesh" ]; then
  echo "ERROR: Frozen template mesh $TEMPLATE/constant/polyMesh not found." >&2
  exit 1
fi

mkdir -p "$OUTDIR"

for a in "${ALPHAS[@]}"; do
  tag=$(printf "a%02d" "$a")
  c="${OUTDIR}/nfwd48_${tag}"

  echo "=========================================="
  echo "Running alpha = ${a} deg -> ${c}"
  echo "=========================================="

  rm -rf "$c"
  cp -r "$TEMPLATE" "$c"
  rm -rf "${c:?}/postProcessing" "${c:?}/log."*
  find "${c:?}" -maxdepth 1 -regex ".*/[1-9][0-9]*" -exec rm -rf {} +

  python3 - "$c" "$a" << 'PY'
import math
import re
import sys
from pathlib import Path

case = Path(sys.argv[1])
alpha_deg = float(sys.argv[2])
rad = math.radians(alpha_deg)

vec_pat = r"\(\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:\s+[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?){2}\s*\)"

u_file = case / "0" / "U"
u_txt = u_file.read_text()

m_vec = re.search(rf"internalField\s+uniform\s*({vec_pat})", u_txt)
if not m_vec:
    raise RuntimeError(f"Could not parse internalField uniform vector in {u_file}")

nums = [float(x) for x in re.findall(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", m_vec.group(1))]
ux0, uy0, uz0 = nums[0], nums[1], nums[2]
umag = math.hypot(ux0, uy0)
ux = umag * math.cos(rad)
uy = umag * math.sin(rad)
vec_str = f"({ux:.8f} {uy:.8f} {uz0:.8f})"

for key in ("Uinlet", "internalField", "value", "freestreamValue"):
    if key == "Uinlet":
        pat = rf"(\bUinlet\s*){vec_pat}"
    else:
        pat = rf"(\b{key}\s+uniform\s*){vec_pat}"
    u_txt = re.sub(pat, rf"\g<1>{vec_str}", u_txt, count=0)

u_file.write_text(u_txt)

lift_str = f"({-math.sin(rad):.8f} {math.cos(rad):.8f} 0)"
drag_str = f"({math.cos(rad):.8f} {math.sin(rad):.8f} 0)"

for dict_path in sorted((case / "system").glob("*")):
    if not dict_path.is_file():
        continue
    txt = dict_path.read_text()
    new_txt = re.sub(rf"(\bliftDir\s*){vec_pat}", rf"\g<1>{lift_str}", txt, count=0)
    new_txt = re.sub(rf"(\bdragDir\s*){vec_pat}", rf"\g<1>{drag_str}", new_txt, count=0)
    if new_txt != txt:
        dict_path.write_text(new_txt)

print(f"Configured alpha={alpha_deg} deg: U={vec_str}, liftDir={lift_str}, dragDir={drag_str}")
PY

  simpleFoam -case "$c" > "$c/log.simpleFoam" 2>&1
  echo "done $c" >> alpha_sweep.log
done
