#!/bin/bash
# usage: scripts/run_sstlm_one.sh 04
set -e
cd ~/OpenFOAM/naca0015-baseline
a=$1
src="alpha_sweep_nfwd48/nfwd48_a${a}"
dst="sstlm_4angle_nfwd48/sstlm_a${a}"
rm -rf "$dst"; cp -r "$src" "$dst"
rm -rf "$dst/postProcessing" "$dst"/log.* "$dst"/[1-9]*
cp sstlm_4angle_nfwd48/sstlm_a00/system/fvSchemes  "$dst/system/"
cp sstlm_4angle_nfwd48/sstlm_a00/system/fvSolution "$dst/system/"
cp sstlm_4angle_nfwd48/sstlm_a00/0/ReThetat sstlm_4angle_nfwd48/sstlm_a00/0/gammaInt "$dst/0/"
sed -i "s/RASModel .*;/RASModel kOmegaSSTLM;/" "$dst/constant/turbulenceProperties"
sed -i "s/model .*;/model kOmegaSSTLM;/" "$dst/constant/momentumTransport"
(cd "$dst" && simpleFoam > log.simpleFoam 2>&1)
echo "done $dst" >> sstlm_4angle_nfwd48/run_sstlm_4angle.log
