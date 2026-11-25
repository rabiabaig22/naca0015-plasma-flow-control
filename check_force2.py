import re, glob, math, os
num = r"([-\d.eE+]+)"
for cd in sorted(glob.glob("**/system/controlDict", recursive=True)):
    case = cd[:-len("/system/controlDict")]
    if "processor" in case: continue
    t = open(cd, errors="ignore").read()
    if "liftDir" not in t: continue
    g = lambda k: re.search(k + r"\s*\(?\s*" + num + r"\s+" + num, t)
    m = g("liftDir"); n = g("dragDir")
    f = case + "/0/U"
    s = open(f, errors="ignore").read() if os.path.exists(f) else ""
    u = re.search(r"freestreamValue\s+uniform\s*\(\s*" + num + r"\s+" + num, s) \
        or re.search(r"internalField\s+uniform\s*\(\s*" + num + r"\s+" + num, s)
    mag = re.search(r"magUInf\s+" + num, t)
    msg = []; info = ""
    if u:
        ux, uy = float(u.group(1)), float(u.group(2))
        a = math.atan2(uy, ux)
        info = f"U={math.hypot(ux,uy):.2f} a={math.degrees(a):.2f}"
        if m and abs(float(m.group(1)) + math.sin(a)) > 2e-3: msg.append("liftDir-x")
        if m and abs(float(m.group(2)) - math.cos(a)) > 2e-3: msg.append("liftDir-y")
        if n and abs(float(n.group(2)) - math.sin(a)) > 2e-3: msg.append("dragDir-y")
        if mag and abs(float(mag.group(1)) - math.hypot(ux, uy)) > 1e-2: msg.append("magUInf")
    else:
        msg.append("no-U-found")
    print(("BAD  " if msg else "ok   ") + case, info, " ".join(msg))
