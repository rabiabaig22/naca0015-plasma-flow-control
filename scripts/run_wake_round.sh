#!/bin/bash
set -e
cd ~/OpenFOAM/naca0015-baseline

OUTDIR="wake_round"
TEMPLATE="schemestudy/r1p00_a0"
mkdir -p "$OUTDIR" mesh

# Format: "<tag>|<build_cgrid_2d_args>"
# 1. N_WAKE up: kwake=1.4 -> N_WAKE=140 (vs 100 baseline)
# 2. N_WAKE down: kwake=0.7 -> N_WAKE=70 (vs 100 baseline)
# 3. N_NORM / normal growth: knorm=1.3 -> finer normal progression / higher N_NORM
# 4. Outer boundary radius: rfar=35.0 (vs 20.0 baseline)
RUNS=(
  "wake140_a0|--nfwd 48 --kwake 1.4"
  "wake070_a0|--nfwd 48 --kwake 0.7"
  "knorm1p3_a0|--nfwd 48 --knorm 1.3"
  "rfar35_a0|--nfwd 48 --rfar 35.0"
)

for entry in "${RUNS[@]}"; do
  tag="${entry%%|*}"
  msh_args="${entry#*|}"
  msh_file="mesh/naca0015_cgrid_r1p00_${tag}.msh"
  c="${OUTDIR}/${tag}"

  echo "=========================================="
  echo "Building mesh and running ${c}"
  echo "=========================================="
  python3 mesh/build_cgrid_2d.py $msh_args --out "$msh_file" > "${OUTDIR}/log.mesh_${tag}" 2>&1
  grep -E "Outlet first cell|Split airfoil|Hexahedra|Mirror check|Cells:" "${OUTDIR}/log.mesh_${tag}" || true

  rm -rf "$c"
  cp -r "$TEMPLATE" "$c"
  rm -rf "${c:?}/"[1-9]* "${c:?}/constant/polyMesh" "${c:?}/postProcessing" "${c:?}/log."*

  gmshToFoam "$msh_file" -case "$c" > "$c/log.gmshToFoam" 2>&1

  python3 - "$c/constant/polyMesh/boundary" << 'PY'
import re, sys
from pathlib import Path
p = Path(sys.argv[1])
t = p.read_text()
for n_, ty in (("front", "empty"), ("back", "empty"), ("airfoil", "wall")):
    t = re.sub(rf"(\b{n_}\s*\{{[^}}]*?\btype\s+)[^\s;]+(\s*;)", rf"\g<1>{ty}\g<2>", t, flags=re.DOTALL)
p.write_text(t)
PY

  checkMesh -case "$c" > "$c/log.checkMesh" 2>&1
  simpleFoam -case "$c" > "$c/log.simpleFoam" 2>&1
  echo "done $c" >> wake_round.log
done
