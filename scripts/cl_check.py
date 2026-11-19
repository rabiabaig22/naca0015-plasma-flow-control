import re, sys, statistics as st
for d in sys.argv[1:]:
    r = [[float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", l)]
         for l in open(f"{d}/postProcessing/forceCoeffs/0/coefficient.dat") if not l.startswith("#")][-500:]
    cl = [x[4] for x in r]; cd = [x[1] for x in r]
    print(f"{d}: Cl mean {st.mean(cl):+.5f} std {st.pstdev(cl):.5f} | Cd mean {st.mean(cd):.5f} std {st.pstdev(cd):.5f}")
