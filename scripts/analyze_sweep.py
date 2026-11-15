import re, math, statistics as st, os

def summary(path):
    rows = []
    for line in open(path):
        if line.startswith("#"):
            continue
        rows.append([float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", line)])
    last = rows[-500:]
    cl = [r[4] for r in last]; cd = [r[1] for r in last]
    return int(rows[-1][0]), st.mean(cl), st.pstdev(cl), st.mean(cd), st.mean(cd[:250]), st.mean(cd[250:])

cases = {0: "naca0015_cgrid_case", 2: "cgrid_alpha_2"}
for a in (4, 6, 8, 10, 12):
    cases[a] = f"sweep/alpha_{a}"
for a in (13, 14, 15, 16):
    cases[a] = f"sweep_chain/alpha_{a}"

print(" alpha  iters      Cl      Cl_std     Cd     Cd drift   L/D")
prev = None
for a in sorted(cases):
    p = f"{cases[a]}/postProcessing/forceCoeffs/0/coefficient.dat"
    if not os.path.exists(p):
        print(f"{a:5d}   missing"); continue
    n, cl, sd, cd, c1, c2 = summary(p)
    drift = 100 * (c2 - c1) / cd
    note = "" if n >= 3000 else "   (still running)"
    slope = f"   dCl/da {(cl - prev[1]) / math.radians(a - prev[0]):.2f}/rad" if prev else ""
    print(f"{a:5d}  {n:5d}  {cl:+8.4f}  {sd:8.4f}  {cd:7.4f}  {drift:+6.2f}%  {cl/cd:6.1f}{slope}{note}")
    prev = (a, cl)
