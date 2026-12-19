"""Follow-up to third_moment_search.py:
(a) precise per-cell third moment of torus states (Richardson in the regularisation eps, the
    deficit being proportional to sqrt(eps), plus raw values at three grid offsets);
    N = 1 triangular and square, and maximisers for N = 2, 3, 4 (regularised objective);
(b) the family zeta^n x squeezed vacuum on a grid wide enough to hold the state.
Writes out/third_moment_lattice.json."""
import json, sys, time, importlib.util
import numpy as np
from math import sqrt, pi
from scipy.optimize import minimize
here = __file__.rsplit("/", 1)[0]
sys.path.insert(0, here)
import husimi1d as H
src = open(here + "/third_moment_search.py").read()
ns = {"__file__": here + "/third_moment_search.py"}
exec(src.split("# 1. Fock states")[0], ns)                      # helpers: SGrid, M_grid, ...
exec("def M_torus" + src.split("def M_torus")[1].split("# 6b.")[0], ns)
M_torus, SGrid, M_grid = ns["M_torus"], ns["SGrid"], ns["M_grid"]
rng = np.random.default_rng(77)
out = {}
t0 = time.time()

def precise(c, tau, G=512):
    raw = [M_torus(c, tau, G=G, off=o)[0] for o in (0.37, 0.11, 0.23)]
    m1 = M_torus(c, tau, G=G, eps_rel=4e-4)[0]; m2 = M_torus(c, tau, G=G, eps_rel=1e-4)[0]
    return {"raw_three_offsets": raw, "regularised_4e-4": m1, "regularised_1e-4": m2, "richardson": 2 * m2 - m1}

out["N=1 triangular"] = precise([1], np.exp(1j * pi / 3))
out["N=1 square"] = precise([1], 1j)
print(out, flush=True)
for N in (2, 3, 4):
    best = (0, None)
    for s in range(5):
        x0 = np.concatenate([rng.normal(size=2 * N), [rng.uniform(-0.5, 0.5), rng.uniform(0.8, 1.6)]])
        def neg(x):
            tau = complex(x[-2], max(abs(x[-1]), 0.3))
            return -M_torus(x[:N] + 1j * x[N:2 * N], tau, M=12, G=64, eps_rel=1e-3)[0]
        r = minimize(neg, x0, method="Powell", options={"maxfev": 1500, "xtol": 1e-3, "ftol": 1e-6})
        if -r.fun > best[0]:
            best = (-r.fun, r.x)
    x = best[1]; tau = complex(x[-2], max(abs(x[-1]), 0.3))
    c = x[:N] + 1j * x[N:2 * N]
    out[f"N={N} maximiser"] = {"objective": best[0], "tau": [tau.real, tau.imag],
                               "c": [[float(v.real), float(v.imag)] for v in c / np.linalg.norm(c)], **precise(c, tau)}
    # the same objective for the triangular N = 1 state, for comparison
    print(N, out[f"N={N} maximiser"], time.time() - t0, flush=True)
out["objective of N=1 triangular (same regularisation, G=64)"] = M_torus([1], np.exp(1j * pi / 3), M=12, G=64, eps_rel=1e-3)[0]

gwide = SGrid(2401, 0.03)
z = gwide.zc(1.0); zb = np.conj(z)
fam = {}
for n in (1, 2, 5):
    for r in (0.5, 1.0, 1.5):
        amp = np.exp(-np.abs(z) ** 2 / 2) * zb ** n * np.exp(-np.tanh(r) * zb ** 2 / 2)
        Q = H.husimi_from_amp(gwide, 1.0, amp)
        edge = max(Q[0].max(), Q[-1].max(), Q[:, 0].max(), Q[:, -1].max()) / Q.max()
        fam[f"zeta^{n} x squeezed vacuum r={r}"] = {"M3": M_grid(gwide, Q), "J_check": H.fisher_J(gwide, Q, 0.5), "edge_rel": float(edge)}
out["squeezed_fock_wide_grid"] = fam
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "out/third_moment_lattice.json", "w"), indent=1)
print(json.dumps(fam, indent=0))
print(out["objective of N=1 triangular (same regularisation, G=64)"])
