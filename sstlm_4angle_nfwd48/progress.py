import re, sys, subprocess
import numpy as np
case, endT = sys.argv[1], 0.4
log = open(f"{case}/log.pimpleFoam", errors="ignore").read()
t = float(re.findall(r"^Time = ([\d.e+-]+)", log, re.M)[-1])
wall = float(re.findall(r"ClockTime = (\d+)", log)[-1])
rate = t / wall
print(f"{case}: t={t:.4f}s of {endT}s ({100*t/endT:.1f}%), wall={wall/3600:.2f} h")
print(f"rate={rate:.2e} sim-s per wall-s -> ETA about {(endT-t)/rate/3600:.1f} h (rough, step size can change)")
print("running ranks:", subprocess.run("pgrep -c pimpleFoam", shell=True, capture_output=True, text=True).stdout.strip())
print("fatal errors:", log.count("FOAM FATAL"))
num = re.compile(r"[-+]?\d+\.\d+(?:e[-+]\d{2})?")
data = {}
for line in open(f"{case}/postProcessing/forceCoeffs/0/coefficient.dat"):
    if line.startswith("#") or not line.strip(): continue
    tok = line.split(None, 1); v = num.findall(tok[1]) if len(tok) > 1 else []
    if len(v) >= 4: data[float(tok[0])] = (v[0], v[3])
T = np.array(sorted(data)); cd = np.array([float(data[k][0]) for k in T]); cl = np.array([float(data[k][1]) for k in T])
tc = 0.15/15   # convective time for chord 0.15 m (use 0.01 for the 0.1 m case)
print(f"t/tc = {T[-1]/tc:.1f}")
for lo, hi in [(T[-1]-6*tc, T[-1]-3*tc), (T[-1]-3*tc, T[-1])]:
    m = (T > lo) & (T <= hi)
    if m.sum():
        print(f"window {lo/tc:5.1f}-{hi/tc:5.1f} tc: Cl mean={cl[m].mean():.3f} [{cl[m].min():.3f},{cl[m].max():.3f}]  Cd mean={cd[m].mean():.4f}")
