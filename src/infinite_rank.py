"""infinite-rank states as limits of truncations.  Thermal state nbar = 1 moved by a Gaussian unitary (displacement (0.6, 0.2), squeezing 0.5, shear 0.6)
(p_n = 2^-(n+1)), truncated to rho_M = (1/Z_M) sum_{n<M} p_n |n><n|, hbar = 0.1, V = cos q, eta = 1.
Checked: N (two-point formula) and Gamma_lin converge as M grows; |N - Gamma_lin|/sigma <= C_R for each M.
Uses the vector-amplitude code of remainder_chain.py.  Writes out/infinite_rank.json."""
import json, sys
import numpy as np
from math import pi, sqrt
here = __file__.rsplit("/", 1)[0]
sys.path.insert(0, here)
src = open(here + "/remainder_chain.py").read().split("def gauss(")[0]
ns = {"__file__": here + "/remainder_chain.py"}
sys.argv = [sys.argv[0], sys.argv[1] if len(sys.argv) > 1 else "out/infinite_rank.json", here + "/../out/constants_rigorous.json"]
exec(src, ns)
run = ns["run"]
hbar = 0.1
q0, p0, sq_, kap = 0.6, 0.2, 0.5, 0.6   # displaced, squeezed and sheared thermal state (an isotropic one gives N = 0)
def hermite_fn(n):
    def f(x):
        xi = (x - q0) / sqrt(hbar * sq_)
        h0 = np.exp(-xi ** 2 / 2); h1 = sqrt(2) * xi * h0
        ph = np.exp(1j * p0 * (x - q0) / hbar + 1j * kap * (x - q0) ** 2 / (2 * hbar))
        if n == 0: return h0 * ph
        a, b = h0, h1
        for j in range(1, n):
            a, b = b, sqrt(2 / (j + 1)) * xi * b - sqrt(j / (j + 1)) * a
        return b * ph
    return f
rows = []
for M in (1, 2, 4, 8, 16, 24):
    funs = [hermite_fn(n) for n in range(M)]
    w = [2.0 ** -(n + 1) for n in range(M)]
    r = run(hbar, 16, 8192, funs, w, f"thermal nbar=1 truncated M={M}", qmax=3.6, pmax=3.6)
    rows.append(r)
    print(M, "J %.6f N %.7f (schr %.7f) Gamma %.7f rem/sigma %.5f Mbar %.3f" % (r["J"], r["N_two_point"], r["N_schroedinger"], r["Gamma_lin"], r["rem_over_sigma"], r["Mbar3"]), flush=True)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
