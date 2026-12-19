"""the sign of the Moyal term.
Convention chosen (that of paper P): every term is written as it enters sigma*J*g = J - N.  Then
  E_2    = +(sigma/2)      E[ sum s~_{p_a} d_abc V(Y_q) W~_{q_b q_c} ]   (paper P),
  E_Moy  = -(eta^2 sigma/6) E[ sum s~_{p_a} d_abc V(Y_q) W~_{p_b p_c} ],
  sigma J g_Q = Gamma + E_2 + E_Moy + (R' + R_Q),   Gamma = J - Gamma_lin.
Check 1 (Theorem 3, coherent mixtures, the 54 cases of coherent_mixtures): recompute Gamma, E_2, E_Moy from closed
forms, take N_Q from the stored two-point value, and compare the residual R' + R_Q = (J - N_Q) - Gamma - E_2 - E_Moy
with the bound of R' (d=1: (sqrt15/6) m_4 sigma^2 sqrt J) plus the bound of R_Q; also with the v1 sign (+|...|).
Check 2 (Theorem 4, the 30 cases of general_scaling): same with the stored Gamma_lin, E2, EMoy (stored as they enter N).
Writes out/moyal_sign.json."""
import json, sys
import numpy as np
from math import pi, sqrt, cosh

COH = sys.argv[1]; SCA = sys.argv[2]; OUT = sys.argv[3]
coh = json.load(open(COH)); sca = json.load(open(SCA))

rng = np.random.default_rng(3)
configs = {
    "one coherent state at (0.3,-0.2)": ([(0.3, -0.2)], [1.0]),
    "three coherent states": ([(0.4, 0.1), (-0.5, 0.3), (0.1, -0.6)], [0.5, 0.3, 0.2]),
    "twelve random coherent states": ([tuple(rng.uniform(-1, 1, 2)) for _ in range(12)], list(rng.random(12))),
    "lattice of 9 states near the maximum q=0": ([(0.25 * i, 0.25 * j) for i in (-1, 0, 1) for j in (-1, 0, 1)], [1.0] * 9),
    "two states at q=pi/2, p=+-0.15": ([(pi / 2, 0.15), (pi / 2, -0.15)], [0.5, 0.5]),
    "two states at q=pi/2, p=0 and 0.3": ([(pi / 2, 0.0), (pi / 2, 0.3)], [0.7, 0.3]),
}


def terms(centres, w, hbar, eta, half=4.2):
    sig2 = hbar / (2 * eta); sig = sqrt(sig2)
    n = max(1, int(round((hbar / 2) / (sig / 10)))); h = (hbar / 2) / n
    x = np.arange(-half, half + 1e-12, h); Q, P = np.meshgrid(x, x, indexing="ij"); dA = h * h
    sp2 = sig2 + hbar / 2
    rho = rq = rp = rqq = rpp = 0
    for (q0, p0), wi in zip(centres, w):
        dq, dp = Q - q0, P - p0
        g = wi * np.exp(-(dq ** 2 + dp ** 2) / (2 * sp2)) / (2 * pi * sp2)
        rho = rho + g; rq = rq - g * dq / sp2; rp = rp - g * dp / sp2
        rqq = rqq + g * (dq ** 2 / sp2 ** 2 - 1 / sp2); rpp = rpp + g * (dp ** 2 / sp2 ** 2 - 1 / sp2)
    m = rho > 1e-300; r = np.where(m, rho, 1)
    sq = sig * np.where(m, rq / r, 0); sp = sig * np.where(m, rp / r, 0)          # dimensionless scores
    Wqq = sig2 * np.where(m, rqq / r, 0); Wpp = sig2 * np.where(m, rpp / r, 0)
    E = lambda f: float(np.sum(rho * f) * dA)
    J = E(sq ** 2 + sp ** 2)
    Gam_lin = E(sq * (1 + np.cos(Q)) * sp)            # I - V'' with V = cos q:  1 + cos q
    V3 = np.sin(Q)                                    # V''' = sin q
    E2 = +(sig / 2) * E(sp * V3 * Wqq)
    EM = -(eta ** 2 * sig / 6) * E(sp * V3 * Wpp)
    return sig, J, Gam_lin, E2, EM


out = {"convention": "terms as they enter sigma J g = J - N (paper P); E_Moy = -(eta^2 sigma/6) E[s~_p V''' W~_pp]",
       "coherent": [], "scaling": []}
worst = {"new": 0, "v1": 0}
k = 0
for hbar in (0.2, 0.1, 0.05):
    for eta in (1.0, 0.7, 0.4):
        for lab, (c, w) in configs.items():
            w = list(np.asarray(w) / np.sum(w)); rec = coh[k]; k += 1
            assert rec["label"] == lab and abs(rec["hbar"] - hbar) < 1e-12 and abs(rec["eta"] - eta) < 1e-12
            sig, J, Gl, E2, EM = terms(c, w, hbar, eta)
            sJg = J - rec["N_Q_two_point"]; Gam = J - Gl
            res_new = sJg - Gam - E2 - EM
            res_v1 = sJg - Gam - E2 + EM                 # v1 wrote +E_Moy with E_Moy = +(eta^2 sigma/6)E[...] = -EM
            bR = (sqrt(15) / 6) * sig ** 2 * sqrt(J)        # R' (paper P Lemma C1, d=1, M_4 = 1)
            bQ = rec["bound"]                               # R_Q (coherent_mixtures), same sigma^2 sqrt J form
            row = {"label": lab, "hbar": hbar, "eta": eta, "sigma": sig, "J": J, "J_stored": rec["J"],
                   "sigma_J_g": sJg, "Gamma": Gam, "E2": E2, "E_Moy": EM, "E_Moy_stored_in_N": rec["E_Moy"],
                   "residual_new": res_new, "residual_v1_sign": res_v1, "bound_Rprime_plus_RQ": bR + bQ,
                   "ratio_new": abs(res_new) / (bR + bQ), "ratio_v1": abs(res_v1) / (bR + bQ)}
            out["coherent"].append(row)
            worst["new"] = max(worst["new"], row["ratio_new"]); worst["v1"] = max(worst["v1"], row["ratio_v1"])
            print("%5.3f %3.1f %-20s J %.4f sJg %+.6f = G %+.6f E2 %+.2e EM %+.2e | res %+.2e (%.3f) | v1 res %+.2e (%.3f) | EM vs stored %+.2e"
                  % (hbar, eta, lab[:20], J, sJg, Gam, E2, EM, res_new, row["ratio_new"], res_v1, row["ratio_v1"], EM + rec["E_Moy"]), flush=True)
out["coherent_worst_ratio"] = dict(worst)
ws = {"new": 0, "v1": 0}
for r in sca:
    s = r["sigma"]; J = r["J"]; unit = s ** 2 * sqrt(J)
    sJg = J - r["N"]; Gam = J - r["Gamma"]; E2 = -r["E2"]; EM = -r["EMoy"]     # stored as they enter N
    res_new = sJg - Gam - E2 - EM; res_v1 = sJg - Gam - E2 + EM
    row = {"state": r["state"], "eta": r["eta"], "hbar": r["hbar"], "sigma": s, "sigma_J_g": sJg, "Gamma": Gam,
           "E2": E2, "E_Moy": EM, "R4/(s^2 sqrtJ)": res_new / unit, "v1 sign residual/(s^2 sqrtJ)": res_v1 / unit}
    out["scaling"].append(row)
    ws["new"] = max(ws["new"], abs(row["R4/(s^2 sqrtJ)"])); ws["v1"] = max(ws["v1"], abs(row["v1 sign residual/(s^2 sqrtJ)"]))
    print("%-28s eta %.1f hbar %.6f  R4/(s2 sqrtJ) %+.4f   v1 sign %+.4f" % (r["state"][:28], r["eta"], r["hbar"],
          row["R4/(s^2 sqrtJ)"], row["v1 sign residual/(s^2 sqrtJ)"]))
out["scaling_worst_abs"] = ws
print("worst", worst, ws)
json.dump(out, open(OUT, "w"), indent=1)
