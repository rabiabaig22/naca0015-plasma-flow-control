import numpy as np

def brentq(h, a, b, n=200):
    fa, fb = h(a), h(b)
    if fa*fb > 0:
        raise ValueError("no sign change")
    for _ in range(n):
        m = 0.5*(a+b); fm = h(m)
        if fa*fm <= 0: b, fb = m, fm
        else: a, fa = m, fm
    return 0.5*(a+b)

N = np.array([32, 48, 64.0])

def extrap(f):
    g = (f[0]-f[1])/(f[1]-f[2])
    h = lambda p: (N[0]**-p - N[1]**-p)/(N[1]**-p - N[2]**-p) - g
    p = brentq(h, 0.1, 6)
    c = (f[1]-f[2])/(N[1]**-p - N[2]**-p)
    return p, f[2] - c*N[2]**-p

for name, f in [("Cd",   [0.01898, 0.01694, 0.01627]),
                ("Cd_p", [0.00700, 0.00525, 0.00485]),
                ("Cd_v", [0.01199, 0.01169, 0.01142])]:
    try:
        print(name, "p=%.2f  f_inf=%.5f" % extrap(np.array(f)))
    except ValueError:
        print(name, "no sign-consistent solution")
