#!/bin/bash
cd ~/OpenFOAM/naca0015-baseline
for n in 32 48 64; do
  if [ ! -f nfwd_study/nfwd${n}_a0/4000/p ]; then
    echo "nfwd${n} not finished yet (no 4000/p). Stopping."; exit 1
  fi
done
for d in nfwd_study/nfwd*_a0; do
  cp schemestudy/r1p00_a0/system/forcesSplit $d/system/
  simpleFoam -case $d -postProcess -func forcesSplit -latestTime > $d/log.forces 2>&1
done
python3 scripts/cd_split.py nfwd_study/nfwd32_a0 nfwd_study/nfwd48_a0 nfwd_study/nfwd64_a0 | tee results/cd_split_nfwd.txt
python3 scripts/cdp_owner.py nfwd_study/nfwd32_a0 nfwd_study/nfwd48_a0 nfwd_study/nfwd64_a0 | tee results/cdp_nfwd.txt
