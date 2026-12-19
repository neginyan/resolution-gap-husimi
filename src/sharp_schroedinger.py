"""Sharpness of Theorem 2' (Proposition 6.4) and of the staircase bound (Corollary 6.5): the entropy production N
from the Schroedinger equation (qdyn1d), for the states of the construction (squeezing e^{2r} = 1/sigma, eta = 1).
V = sum_a c_a cos q_a is fully separable and the states are products, so N, J, Gamma_lin are sums over the modes
and each mode is computed alone.  The thermal mode (nbar = 1/sigma) is invariant under time reversal, so its N is 0
exactly; its J = 1/(1+nbar) and Gamma_lin = 0 are exact as well.
Power check: the main term of the bound times 1.1 (d = 2, J = 2, sigma = 0.005).
usage: python3 sharp_schroedinger.py ../out/sharp_schroedinger.json [quick]
"""
import json, sys
import numpy as np
from math import sqrt, cosh, tanh, log
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import qdyn1d as D
from sharp_gauss import mode as gmode, squeezed as gsq, V_for, thermal as gth

OUT = sys.argv[1]; QUICK = len(sys.argv) > 2 and sys.argv[2] == "quick"
VDIR = (1 / sqrt(2), 1 / sqrt(2))
GRIDS = {0.1: (1024, 0.006, 1.5), 0.05: (2048, 0.003, 1.0), 0.005: (4096, 0.0002, 0.3)}


def sqz(G, q0, p0, r):
    a = 1 / cosh(2 * r) + 1j * tanh(2 * r); x = G.x - q0
    return np.exp(-a * x ** 2 / (2 * G.hbar) + 1j * p0 * x / G.hbar)


def comps(G, sig, V):
    r = 0.5 * log(1 / sig)
    if V <= 0:
        return [(sqz(G, 0, 0, r), 1.0)]
    s = sqrt(V); h = 0.4 * sig
    n = int(np.ceil(4.5 * s / h)); d = np.arange(-n, n + 1) * (4.5 * s / n)
    w = np.exp(-d ** 2 / (2 * V)); w /= w.sum()
    return [(sqz(G, di * VDIR[0], di * VDIR[1], r), wi) for di, wi in zip(d, w)]


def one_mode(G, sig, V, c):
    cs = comps(G, sig, V)
    Q, dQ = D.husimi_and_rate(G, [x[0] for x in cs], [x[1] for x in cs], lambda x: c * np.cos(x))
    p = D.production(G, Q, dQ, 1.0)
    Gam = p["s2"] * np.sum(p["rho"] * p["sq"] * (1 + c * np.cos(G.Qg)) * p["sp"]) * G.area()
    return {"N": float(p["N"]), "J": float(p["J"]), "Gamma_lin": float(Gam), "mass": float(Q.sum() * G.area()),
            "n_components": len(cs)}


res = {"d2": [], "d3": []}
cases2 = [(0.1, 2.0), (0.1, 1.5), (0.1, 1.2), (0.05, 2.0), (0.05, 1.5), (0.05, 1.2), (0.005, 2.0)]
cases3 = [(0.1, 1.5), (0.1, 2.5), (0.1, 3.0), (0.05, 1.5), (0.05, 2.5), (0.05, 3.0)]
if QUICK:
    cases2 = [(0.1, 2.0), (0.1, 1.5)]; cases3 = [(0.1, 2.5)]
grids = {}
for sig, J in cases2:
    nx, dx, pm = GRIDS[sig]
    G = grids.setdefault(sig, D.PhaseGrid(2 * sig ** 2, nx=nx, dx=dx, pmax=pm))
    m1 = one_mode(G, sig, 0.0, 1.0)
    J1e, _ = gmode(*gsq(sig), 1.0, sig)
    V2 = V_for(J - J1e, sig)
    m2 = one_mode(G, sig, V2, 0.5)
    Jt = m1["J"] + m2["J"]; N = m1["N"] + m2["N"]; Gl = m1["Gamma_lin"] + m2["Gamma_lin"]
    main = 1 - N / Jt; bnd = 0.25 * (Jt - 1) / Jt
    row = {"sigma": sig, "hbar": 2 * sig ** 2, "J_target": J, "J": Jt, "mode1": m1, "mode2": m2,
           "one_minus_R": main, "one_minus_Gamma_over_J": 1 - Gl / Jt, "bound": bnd,
           "diff_over_sigma": (main - bnd) / sig, "remainder_over_sigma": (N - Gl) / sig,
           "power_1.1_broken": bool(main < 1.1 * bnd), "holds": bool(main >= bnd)}
    res["d2"].append(row)
    print("d2 sig %.3f J %.4f (target %.2f)  1-R %.6f  1-G/J %.6f  bound %.6f  diff/sig %.3f  rem/sig %+.4f  1.1x broken %s"
          % (sig, Jt, J, main, row["one_minus_Gamma_over_J"], bnd, row["diff_over_sigma"], row["remainder_over_sigma"], row["power_1.1_broken"]), flush=True)
for sig, J in cases3:
    nx, dx, pm = GRIDS[sig]
    G = grids.setdefault(sig, D.PhaseGrid(2 * sig ** 2, nx=nx, dx=dx, pmax=pm))
    m1 = one_mode(G, sig, 0.0, 1.0)
    if J <= 2.0:
        J3e, _ = gmode(*gth(sig), 0.25, sig)
        m3 = {"N": 0.0, "J": J3e, "Gamma_lin": 0.0, "note": "thermal nbar = 1/sigma, exact"}
        m2 = one_mode(G, sig, V_for(J - 1 - J3e, sig), 0.5)
    else:
        m2 = one_mode(G, sig, 0.0, 0.5)
        J2e, _ = gmode(*gsq(sig), 0.5, sig)
        m3 = one_mode(G, sig, V_for(J - 1 - J2e, sig), 0.25)
    Jt = m1["J"] + m2["J"] + m3["J"]; N = m1["N"] + m2["N"] + m3["N"]; Gl = m1["Gamma_lin"] + m2["Gamma_lin"] + m3["Gamma_lin"]
    stair = 0.25 * min(1, max(0, Jt - 1)) + 0.375 * min(1, max(0, Jt - 2))
    main = 1 - N / Jt; bnd = stair / Jt
    row = {"sigma": sig, "J_target": J, "J": Jt, "modes": [m1, m2, m3], "one_minus_R": main, "staircase_bound": bnd,
           "theorem2prime_bound": 0.25 * (Jt - 1) / Jt, "diff_over_sigma": (main - bnd) / sig,
           "remainder_over_sigma": (N - Gl) / sig, "holds": bool(main >= bnd)}
    res["d3"].append(row)
    print("d3 sig %.3f J %.4f  1-R %.6f  stair %.6f  thm2' %.6f  diff/sig %.3f  rem/sig %+.4f"
          % (sig, Jt, main, bnd, row["theorem2prime_bound"], row["diff_over_sigma"], row["remainder_over_sigma"]), flush=True)
json.dump(res, open(OUT, "w"), indent=1)
