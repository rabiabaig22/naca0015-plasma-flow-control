import re, statistics as st
def stats(d):
    p = f"{d}/postProcessing/forceCoeffs/0/coefficient.dat"
    r = [[float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", l)] for l in open(p) if not l.startswith("#")][-500:]
    cl = [x[4] for x in r]; cd = [x[1] for x in r]
    return int(r[-1][0]), st.mean(cl), st.pstdev(cl), st.mean(cd), st.pstdev(cd)
def cells(d):
    for l in open(f"{d}/log.checkMesh"):
        m = re.match(r"\s+cells:\s+(\d+)", l)
        if m: return int(m.group(1))
rows = [("baseline (150, bump 0.12)", "schemestudy/r1p00_a{a}", 34500),
        ("airfoil cells x2 (300)", "oneatatime/kaf2_a{a}", None),
        ("airfoil cells x3 (450)", "oneatatime2/kaf3_a{a}", None),
        ("airfoil cells x4 (600)", "oneatatime2/kaf4_a{a}", None),
        ("bump 0.06, 150 cells", "oneatatime2/bump006_a{a}", None),
        ("bump 0.25, 150 cells", "oneatatime2/bump025_a{a}", None)]
for a in (0, 4):
    print(f"\n=== alpha = {a} deg, second-order ===")
    print(f"{'variant':26s} {'cells':>7s} {'iters':>6s} {'Cl':>9s} {'Cd':>9s} {'Cd_std':>8s}  change")
    b = prev = None
    for label, pat, n in rows:
        d = pat.format(a=a)
        try:
            it, cl, scl, cd, scd = stats(d); nc = n or cells(d)
        except Exception as e:
            print(f"{label:26s} not readable ({type(e).__name__})"); continue
        note = ""
        if b is None: b = (cl, cd)
        else:
            note = f"Cd {100*(cd-b[1])/b[1]:+.2f}%" + (f"  Cl {100*(cl-b[0])/abs(b[0]):+.2f}%" if a else "")
            if "cells x" in label and prev: note += f"   step Cd {100*(cd-prev)/prev:+.2f}%"
        flag = "  (unfinished)" if it < 4000 else ""
        print(f"{label:26s} {nc:7d} {it:6d} {cl:+9.4f} {cd:9.5f} {scd:8.5f}  {note}{flag}")
        if "cells x" in label or "baseline" in label: prev = cd
