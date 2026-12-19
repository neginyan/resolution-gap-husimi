"""Task C1: the near-cut expansion J = 1 - pi hbar sum_j Lap Q(z_j) t ln(1/t) + O(t), one mode, hbar = 1,
t = sigma^2 - hbar/2.  For states F(zeta) = sum c_n zeta^n / sqrt(n!) (finitely many simple zeros):
coefficient  A = pi hbar sum_j Lap Q(z_j),  Lap Q(z_j) = 4 |F'(zeta_j)|^2 e^{-|zeta_j|^2} / (2 pi hbar * 2 hbar).
Checked: (1 - J - A t ln(1/t)) / t stays bounded as t -> 0; with 0.8 A or 1.2 A it drifts like -+0.2 A ln(1/t)
(power check).  Writes out/nearcut_simple.json."""
import json, sys
import numpy as np
from math import factorial, sqrt, pi
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import husimi1d as H
hbar = 1.0
g = H.Grid(1601, 0.0125)
states = {
    "Fock 1": [0, 1],
    "(|1>+|2>)/sqrt2": [0, 1, 1],
    "|0>+2i|3>": [1, 0, 0, 2j],
    "two close zeros (zeta-0.3)(zeta+0.3)": None,
    "random degree 5": None,
}
rng = np.random.default_rng(5)
out = {}
for name, c in states.items():
    if name.startswith("two close"):
        # (zeta^2 - 0.09) = sqrt2 * zeta^2/sqrt(2!) - 0.09
        c = [-0.09, 0, sqrt(2)]
    if name.startswith("random"):
        c = list(rng.normal(size=6) + 1j * rng.normal(size=6))
    c = np.asarray(c, complex); c = c / np.linalg.norm(c)
    # polynomial in zeta: P(zeta) = sum c_n / sqrt(n!) zeta^n
    coef = np.array([c[n] / sqrt(factorial(n)) for n in range(len(c))])
    roots = np.roots(coef[::-1])
    dP = np.polyder(np.poly1d(coef[::-1]))
    lapQ = [4 * abs(dP(z)) ** 2 * np.exp(-abs(z) ** 2) / (2 * pi * hbar * 2 * hbar) for z in roots]
    A = pi * hbar * sum(lapQ)
    Q = H.husimi_from_amp(g, hbar, H.amp_fock_sum(g, hbar, c))
    rows = []
    for t in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5):
        eta = hbar / (2 * (hbar / 2 + t))
        J = H.J_of_Q(g, hbar, eta, Q)
        L = t * np.log(1 / t)
        rows.append({"t": t, "1-J": 1 - J, "A t ln(1/t)": A * L, "(1-J-A t ln)/t": (1 - J - A * L) / t,
                     "with 0.8A": (1 - J - 0.8 * A * L) / t, "with 1.2A": (1 - J - 1.2 * A * L) / t})
    out[name] = {"zeros_zeta": [[float(z.real), float(z.imag)] for z in roots], "A = pi hbar sum Lap Q(z_j)": A, "rows": rows}
    print(name, "A=%.5f" % A, [(r["t"], round(r["(1-J-A t ln)/t"], 3), round(r["with 0.8A"], 2), round(r["with 1.2A"], 2)) for r in rows], flush=True)
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "out/nearcut_simple.json", "w"), indent=1)
