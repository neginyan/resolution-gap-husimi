"""Added after the first run of twomode_products.py: the product examples at hbar = 0.0125 and 0.025, where the
slack of the unstable mode (about sigma, out/twomode_mode1_trend.json) is small enough for the power check
'kappa_perp doubled' to have a chance of breaking.  V = cos q1 + 0.5 cos q2, eta = 1.  Writes out/twomode_small_hbar.json."""
import json, sys
import numpy as np
from math import sqrt, cosh, tanh, pi, e, log
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import qdyn1d as D

KAP = 0.25
WDIR = (1 / sqrt(2), -1 / sqrt(2))


def sq(G, q0, p0, r):
    a = 1 / cosh(2 * r) + 1j * tanh(2 * r); x = G.x - q0
    return np.exp(-a * x ** 2 / (2 * G.hbar) + 1j * p0 * x / G.hbar)


def stats(G, comps, V, Vpp):
    Q, dQ = D.husimi_and_rate(G, [c[0] for c in comps], [c[1] for c in comps], V)
    p = D.production(G, Q, dQ, 1.0)
    Gam = p["s2"] * np.sum(p["rho"] * p["sq"] * (1 - Vpp(G.Qg)) * p["sp"]) * G.area()
    m = p["mask"]; S = -np.sum(np.where(m, p["rho"] * np.log(np.where(m, p["rho"], 1)), 0)) * G.area()
    return {"N": float(p["N"]), "J": float(p["J"]), "Gamma_lin": float(Gam), "S_W": float(S),
            "valid": bool(p["J"] <= 1.001 and Q.sum() * G.area() > 0.999)}


def wmix(G, r, lam):
    if lam == 0:
        return [(sq(G, 0, 0, r), 1.0)]
    s = sqrt(lam * G.hbar); width = sqrt(G.hbar / 2) * np.exp(r)
    n = int(np.ceil(4.5 * s / (0.4 * width))); d = np.arange(-n, n + 1) * (4.5 * s / n)
    w = np.exp(-d ** 2 / (2 * s * s)); w /= w.sum()
    return [(sq(G, di * WDIR[0], di * WDIR[1], r), wi) for di, wi in zip(d, w)]


out = {}
for hbar, r1 in ((0.025, 1.8), (0.0125, 2.1)):
    G = D.PhaseGrid(hbar, nx=2048, dx=0.0075, pmax=3.0)
    m1 = stats(G, [(sq(G, 0, 0, r1), 1.0)], np.cos, lambda x: -np.cos(x))
    rows = []
    for r2 in (1.0, 1.5):
        for lam in (0.0, 2.0, 6.0):
            m2 = stats(G, wmix(G, r2, lam), lambda x: 0.5 * np.cos(x), lambda x: -0.5 * np.cos(x))
            if not (m1["valid"] and m2["valid"]):
                rows.append({"r2": r2, "lam": lam, "valid": False}); continue
            J = m1["J"] + m2["J"]; Gl = m1["Gamma_lin"] + m2["Gamma_lin"]; N = m1["N"] + m2["N"]
            main = 1 - Gl / J; bnd = KAP * (J - 1) / J
            row = {"r2": r2, "lam": lam, "valid": True, "J": J, "R": N / J, "main": main, "bound": bnd,
                   "effective_kappa": main * J / (J - 1), "Gamma2_over_J2": m2["Gamma_lin"] / m2["J"],
                   "slack_mode1": m1["J"] - m1["Gamma_lin"], "slack_mode2": m2["J"] - m2["Gamma_lin"] - KAP * m2["J"],
                   "power_2kappa_broken": bool(main < 2 * KAP * (J - 1) / J), "remainder_over_sigma": (N - Gl) / sqrt(hbar / 2)}
            rows.append(row)
            print(hbar, r2, lam, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    out[str(hbar)] = {"mode1": m1, "r1": r1, "rows": rows}
json.dump(out, open(sys.argv[1], "w"), indent=1)
