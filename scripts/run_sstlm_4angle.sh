#!/usr/bin/env bash
set -euo pipefail

cd ~/OpenFOAM/naca0015-baseline

SRC_DIR="alpha_sweep_nfwd48"
DST_DIR="sstlm_4angle_nfwd48"
RETHETAT_VAL="${RETHETAT_VAL:-${RETHETA_VAL:-879.7}}"
GAMMA_INT_VAL="${GAMMA_INT_VAL:-1.0}"
ANGLES=("00" "04" "08" "14")

mkdir -p "$DST_DIR"
LOG_FILE="${DST_DIR}/run_sstlm_4angle.log"
: > "$LOG_FILE"

write_gamma_int() {
    local target="$1"
    cat <<EOF > "$target"
/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\\\      /  F i e l d         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  v2412
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{
    format      ascii;
    class       volScalarField;
    object      gammaInt;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

dimensions      [0 0 0 0 0 0 0];

internalField   uniform ${GAMMA_INT_VAL};

boundaryField
{
    inlet
    {
        type            freestream;
        freestreamValue uniform ${GAMMA_INT_VAL};
    }
    outlet
    {
        type            freestream;
        freestreamValue uniform ${GAMMA_INT_VAL};
    }
    farfield_top
    {
        type            freestream;
        freestreamValue uniform ${GAMMA_INT_VAL};
    }
    farfield_bottom
    {
        type            freestream;
        freestreamValue uniform ${GAMMA_INT_VAL};
    }
    airfoil
    {
        type            zeroGradient;
    }
    front
    {
        type            empty;
    }
    back
    {
        type            empty;
    }
}

// ************************************************************************* //
EOF
}

write_rethetat() {
    local target="$1"
    cat <<EOF > "$target"
/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\\\      /  F i e l d         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  v2412
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{
    format      ascii;
    class       volScalarField;
    object      ReThetat;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

dimensions      [0 0 0 0 0 0 0];

internalField   uniform ${RETHETAT_VAL};

boundaryField
{
    inlet
    {
        type            freestream;
        freestreamValue uniform ${RETHETAT_VAL};
    }
    outlet
    {
        type            freestream;
        freestreamValue uniform ${RETHETAT_VAL};
    }
    farfield_top
    {
        type            freestream;
        freestreamValue uniform ${RETHETAT_VAL};
    }
    farfield_bottom
    {
        type            freestream;
        freestreamValue uniform ${RETHETAT_VAL};
    }
    airfoil
    {
        type            zeroGradient;
    }
    front
    {
        type            empty;
    }
    back
    {
        type            empty;
    }
}

// ************************************************************************* //
EOF
}

set_sstlm_model() {
    local case_dir="$1"
    local turb_file="${case_dir}/constant/turbulenceProperties"

    if [ ! -f "$turb_file" ]; then
        echo "ERROR: Missing $turb_file" >&2
        exit 1
    fi

    python3 - "$turb_file" <<'PYEOF'
import re, sys
from pathlib import Path

p = Path(sys.argv[1])
txt = p.read_text(errors="ignore")
new_txt, count = re.subn(
    r"(\bRASModel\s+)kOmegaSST\b(?!LM)",
    r"\1kOmegaSSTLM",
    txt,
    count=1,
)
if count == 0:
    raise RuntimeError(f"Could not find 'RASModel kOmegaSST' in {p}")
p.write_text(new_txt)
PYEOF
}

for a in "${ANGLES[@]}"; do
    src_case="${SRC_DIR}/nfwd48_a${a}"
    dst_case="${DST_DIR}/sstlm_a${a}"

    if [ ! -d "$src_case" ]; then
        echo "ERROR: Missing source case $src_case" >&2
        exit 1
    fi

    echo "Preparing ${dst_case} from ${src_case}..."
    rm -rf "$dst_case"
    cp -r "$src_case" "$dst_case"
    rm -rf "${dst_case}/postProcessing" "${dst_case}/log."*

    set_sstlm_model "$dst_case"
    write_gamma_int "${dst_case}/0/gammaInt"
    write_rethetat "${dst_case}/0/ReThetat"

    echo "Running simpleFoam for ${dst_case} (ReThetat=${RETHETAT_VAL})..."
    simpleFoam -case "$dst_case" > "${dst_case}/log.simpleFoam" 2>&1

    if [ -f "nfwd_study/nfwd48_a0/system/forcesSplit" ]; then
        cp "nfwd_study/nfwd48_a0/system/forcesSplit" "${dst_case}/system/"
        simpleFoam -case "$dst_case" -postProcess -func forcesSplit -latestTime > "${dst_case}/log.forcesSplit" 2>&1 || true
    fi

    echo "done ${dst_case}" >> "$LOG_FILE"
done

echo "All 4 kOmegaSSTLM angles complete."
