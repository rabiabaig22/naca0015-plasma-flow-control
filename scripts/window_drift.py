import re, statistics as st
def rows(d):
    p = f"{d}/postProcessing/forceCoeffs/0/coefficient.dat"
    return [[float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", l)]
            for l in open(p) if not l.startswith("#")]
pats = ["schemestudy/r1p00_a{a}", "oneatatime/kaf2_a{a}", "oneatatime2/kaf3_a{a}",
        "oneatatime2/kaf4_a{a}", "oneatatime2/bump006_a{a}", "oneatatime2/bump025_a{a}"]
for a in (0, 4):
    print(f"\nalpha={a}  (prev 500 -> last 500)")
    for pat in pats:
        d = pat.format(a=a)
        try:
            r = rows(d)
        except Exception as e:
            print(d, "unreadable"); continue
        w0, w1 = r[-1000:-500], r[-500:]
        m = lambda w, i: st.mean(x[i] for x in w)
        dcd = 100*(m(w1,1)-m(w0,1))/m(w0,1)
        dcl = 100*(m(w1,4)-m(w0,4))/abs(m(w0,4)) if a else 0
        print(f"{d:34s} dCd {dcd:+.3f}%  dCl {dcl:+.3f}%")
