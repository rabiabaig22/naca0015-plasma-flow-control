#!/usr/bin/env bash
set -e

COEFF_GLOB="sstlm_4angle_nfwd48/sstlm_a14_urans/postProcessing/forceCoeffs/*/coefficient.dat"

echo "[Watcher] Monitoring sstlm_a14_urans until t >= 0.400s..."
while true; do
    T_NOW=$(tail -n 1 $COEFF_GLOB | awk '{print $1}')
    DONE=$(python3 -c "print(1 if float('${T_NOW}') >= 0.3995 else 0)")
    if [ "$DONE" -eq 1 ]; then
        echo "[Watcher] Target reached: t = ${T_NOW}s! Finalizing Phase 1..."
        break
    fi
    echo "[$(date +%H:%M:%S)] sstlm_a14_urans at t = ${T_NOW}s — waiting 60s..."
    sleep 60
done

# 1. Stationarity & 4-way Phase 1 validation
python3 stationarity.py sstlm_4angle_nfwd48/sstlm_a14_urans
python3 verify_phase1_completion.py
python3 validate_phase1_polar.py
cp phase1_validation_polar.png /mnt/c/Users/newpr/OneDrive/Desktop/

# 2. Patch BASELINE_URANS[14.0] in extract_phase2_dataset.py
python3 - << 'PYEOF'
import glob, re
from pathlib import Path
import numpy as np

files = sorted(glob.glob("sstlm_4angle_nfwd48/sstlm_a14_urans/postProcessing/forceCoeffs/*/coefficient.dat"))
rows = []
num_re = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
for fp in files:
    with open(fp) as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                vals = [float(x) for x in num_re.findall(s)]
                if len(vals) >= 8:
                    rows.append((vals[0], vals[1], vals[4], vals[7]))

dedup = {r[0]: r for r in rows}
arr = np.array([dedup[t] for t in sorted(dedup.keys())], dtype=float)
t_end = float(arr[-1, 0])
mask = arr[:, 0] >= (t_end - 0.20)
cd_mean, cl_mean, cm_mean = float(np.mean(arr[mask, 1])), float(np.mean(arr[mask, 2])), float(np.mean(arr[mask, 3]))

target = Path("extract_phase2_dataset.py")
new_entry = f"    14.0: ({cl_mean:.4f}, {cd_mean:.5f}, {cm_mean:.4f}),  # Verified at t={t_end:.3f}s"
updated, n = re.subn(r"^\s*14\.0:\s*\([^)]+\),.*$", new_entry, target.read_text(), flags=re.MULTILINE)
assert n == 1, "Failed to match 14.0 entry"
target.write_text(updated)
print("[Watcher] Patched extract_phase2_dataset.py ->", new_entry)
PYEOF

# 3. Unpause plasma_a12_val so it finishes its 0.40s validation run
PAUSED_PIDS=$(ps -eo pid,stat,args | awk '$2 ~ /^T/ && $0 ~ /pimpleFoam/ {print $1}')
if [ -n "$PAUSED_PIDS" ]; then
    kill -CONT $PAUSED_PIDS
    echo "[Watcher] Resumed plasma_a12_val PIDs: $PAUSED_PIDS"
fi

echo "[Watcher] Phase 1 complete and plasma_a12_val resumed!"

# 4. Pack compact cloud tarball once extract_phase2_dataset.py is fully patched
tar --exclude='processor*' \
    --exclude='VTK' \
    --exclude='log.*' \
    --exclude='plasma_opt_*' \
    --exclude='0.[0-9]*' \
    -czf phase2_plasma_sweep_cloud.tar.gz \
    phase2_plasma_sweep/ \
    extract_phase2_dataset.py
echo "[Watcher] Packed phase2_plasma_sweep_cloud.tar.gz ($(du -h phase2_plasma_sweep_cloud.tar.gz | cut -f1))"
