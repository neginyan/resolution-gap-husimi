"""the slack of the unstable mode, 1 - Gamma_lin/J for the best pure squeezed state of one mode,
V = cos q, eta = 1, as hbar decreases.  This slack is what keeps the two-mode examples away from the bound of
Theorem 2' at finite hbar.  Writes out/twomode_mode1_trend.json."""
import json, sys
import numpy as np
from math import sqrt, cosh, tanh
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import qdyn1d as D

out = {}
for hbar, nx, dx, pmax in ((0.1, 1024, 0.016, 4.0), (0.05, 1024, 0.016, 4.0), (0.025, 1536, 0.01, 3.5), (0.0125, 2048, 0.0075, 3.0)):
    G = D.PhaseGrid(hbar, nx=nx, dx=dx, pmax=pmax)
    rows = {}
    for r in (1.2, 1.5, 1.8, 2.1, 2.4):
        a = 1 / cosh(2 * r) + 1j * tanh(2 * r)
        psi = np.exp(-a * G.x ** 2 / (2 * hbar))
        Q, dQ = D.husimi_and_rate(G, [psi], [1.0], lambda x: np.cos(x))
        p = D.production(G, Q, dQ, 1.0)
        Gam = p["s2"] * np.sum(p["rho"] * p["sq"] * (1 + np.cos(G.Qg)) * p["sp"]) * G.area()
        valid = bool(abs(p["J"] - 1) < 1e-3 and Q.sum() * G.area() > 0.999)
        rows["r=%.1f" % r] = {"J": float(p["J"]), "N": float(p["N"]), "Gamma_lin": float(Gam), "valid": valid,
                              "slack_1_minus_Gamma": float(1 - Gam), "one_minus_R": float(1 - p["N"] / p["J"])}
        print(hbar, r, rows["r=%.1f" % r], flush=True)
    v = {k: x for k, x in rows.items() if x["valid"]}
    bk = min(v, key=lambda k: v[k]["slack_1_minus_Gamma"])
    out[str(hbar)] = {"rows": rows, "best": bk, "best_slack": v[bk]["slack_1_minus_Gamma"], "sigma": sqrt(hbar / 2)}
    print("best", hbar, bk, v[bk]["slack_1_minus_Gamma"], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
