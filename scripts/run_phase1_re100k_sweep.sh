#!/usr/bin/env bash
set -euo pipefail
cd ~/OpenFOAM/naca0015-baseline

TEMPLATE="phase1_c010_template"
OUTDIR="phase1_re100k_sweep"
ALPHAS=(0 4 8 10 12 14 15 16 18 20)

mkdir -p "$OUTDIR"

for a in "${ALPHAS[@]}"; do
  tag=$(printf "a%02d" "$a")
  c="${OUTDIR}/c010_${tag}"
  echo "=========================================="
  echo "[Phase 1 Re=1e5] Running alpha = ${a} deg -> ${c}"
  echo "=========================================="

  rm -rf "$c"
  cp -r "$TEMPLATE" "$c"

  python3 - "$c" "$a" << 'PY'
import math, re, sys
from pathlib import Path

case = Path(sys.argv[1])
alpha_deg = float(sys.argv[2])
rad = math.radians(alpha_deg)
vec_pat = r"\(\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:\s+[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?){2}\s*\)"

u_file = case / "0" / "U"
u_txt = u_file.read_text()
ux = 15.0 * math.cos(rad)
uy = 15.0 * math.sin(rad)
vec_str = f"({ux:.8f} {uy:.8f} 0)"

for key in ("Uinlet", "internalField", "value", "freestreamValue"):
    pat = rf"(\bUinlet\s*){vec_pat}" if key == "Uinlet" else rf"(\b{key}\s+uniform\s*){vec_pat}"
    u_txt = re.sub(pat, rf"\g<1>{vec_str}", u_txt)
u_file.write_text(u_txt)

lift_str = f"({-math.sin(rad):.8f} {math.cos(rad):.8f} 0)"
drag_str = f"({math.cos(rad):.8f} {math.sin(rad):.8f} 0)"

for dict_path in sorted((case / "system").glob("*")):
    if dict_path.is_file():
        txt = dict_path.read_text()
        new_txt = re.sub(rf"(\bliftDir\s*){vec_pat}", rf"\g<1>{lift_str}", txt)
        new_txt = re.sub(rf"(\bdragDir\s*){vec_pat}", rf"\g<1>{drag_str}", new_txt)
        if new_txt != txt:
            dict_path.write_text(new_txt)
PY

  simpleFoam -case "$c" > "$c/log.simpleFoam" 2>&1
  touch "$c/DONE"
  echo "[DONE] $c"
done
