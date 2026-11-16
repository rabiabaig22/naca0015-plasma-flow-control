import re, statistics as st, os
def stats(d):
    p = f"{d}/postProcessing/forceCoeffs/0/coefficient.dat"
    r = [[float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", l)] for l in open(p) if not l.startswith("#")][-500:]
    cl = [x[4] for x in r]; cd = [x[1] for x in r]
    return int(r[-1][0]), st.mean(cl), st.pstdev(cl), st.mean(cd), st.pstdev(cd)
def cells(d):
    for l in open(f"{d}/log.checkMesh"):
        m = re.match(r"\s+cells:\s+(\d+)", l)
        if m: return int(m.group(1))
for a in (0, 4):
    print(f"\n=== alpha = {a} deg, second-order, one change at a time ===")
    print(f"{'variant':16s} {'cells':>7s} {'iters':>6s} {'Cl':>9s} {'Cd':>9s} {'Cd_std':>8s}  change vs baseline")
    b = stats(f"schemestudy/r1p00_a{a}")
    print(f"{'baseline':16s} {34500:7d} {b[0]:6d} {b[1]:+9.4f} {b[3]:9.5f} {b[4]:8.5f}")
    for v, label in (("kaf2", "airfoil cells x2"), ("kwake2", "wake cells x2"), ("knorm2", "normal growth /2"), ("rfar40", "farfield 40 chords")):
        d = f"oneatatime/{v}_a{a}"
        try: n, cl, scl, cd, scd = stats(d)
        except Exception as e: print(f"{label:16s} not readable ({e})"); continue
        extra = f"  Cl {100*(cl-b[1])/abs(b[1]):+.2f}%" if a else ""
        print(f"{label:16s} {cells(d):7d} {n:6d} {cl:+9.4f} {cd:9.5f} {scd:8.5f}  Cd {100*(cd-b[3])/b[3]:+.2f}%{extra}")
