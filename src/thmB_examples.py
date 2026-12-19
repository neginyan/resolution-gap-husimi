"""Theorem B (upper bound for the Wehrl entropy production) on two examples at the cut, hbar = 0.05:
(a) one mode, V = cos q, squeezed vacuum at q = 0 with r = 1.5 (narrow along v = (q+p)/sqrt2);
(b) two modes, V = cos q1 + (1/2) cos q2, the product of (a) and the squeezed vacuum with r = 1.0 in mode 2
    (the pure product state of the two-mode examples, R = 0.707).
tau(q) = sum_a |S_aa(q_a)| with S_aa = (1 - V_a'')/2 = (1 + c_a cos q_a)/2; E_Q[tau] in closed form for the Gaussian
Husimi function, E[cos q] = exp(-Var_Q(q)/2).  N from the Schroedinger equation (qdyn1d).
usage: python3 thmB_examples.py ../out/thmB_examples.json"""
import json, sys
import numpy as np
from math import sqrt, cosh, tanh, exp
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import qdyn1d as D

hbar = 0.05; sig = sqrt(hbar / 2)
G = D.PhaseGrid(hbar, nx=1024, dx=0.016, pmax=4.0)
res = {"hbar": hbar, "sigma": sig}


def mode(r, c):
    a = 1 / cosh(2 * r) + 1j * tanh(2 * r)
    psi = np.exp(-a * G.x ** 2 / (2 * hbar))
    Q, dQ = D.husimi_and_rate(G, [psi], [1.0], lambda x: c * np.cos(x))
    p = D.production(G, Q, dQ, 1.0)
    varq = hbar / 2 * cosh(2 * r) + hbar / 2                 # Husimi variance of q
    Etau = 0.5 * (1 + c * exp(-varq / 2))
    return {"N": float(p["N"]), "J": float(p["J"]), "E_tau": Etau, "sup_tau": 0.5 * (1 + abs(c))}


m1 = mode(1.5, 1.0); m2 = mode(1.0, 0.5)
res["one_mode"] = dict(m1, R=m1["N"] / m1["J"])
J = m1["J"] + m2["J"]; N = m1["N"] + m2["N"]
res["two_modes"] = {"N": N, "J": J, "R": N / J, "E_tau": m1["E_tau"] + m2["E_tau"], "sup_tau": m1["sup_tau"] + m2["sup_tau"],
                    "E_tau_over_J": (m1["E_tau"] + m2["E_tau"]) / J, "sup_tau_over_J": (m1["sup_tau"] + m2["sup_tau"]) / J}
res["checks"] = {"one_mode_N_le_Etau": m1["N"] <= m1["E_tau"], "two_modes_N_le_Etau": N <= m1["E_tau"] + m2["E_tau"]}
print(json.dumps(res, indent=1))
json.dump(res, open(sys.argv[1], "w"), indent=1)
