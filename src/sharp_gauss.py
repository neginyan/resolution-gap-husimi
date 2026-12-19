"""Sharpness of Theorem 2' (Proposition 6.4) and of the staircase bound (Corollary 6.5): exact Gaussian formulas.

Fully separable V(q) = sum_a c_a cos q_a, eta = 1 (sigma^2 = hbar/2).  For a centred Gaussian Husimi function of one
mode with variances A (along v = (q+p)/sqrt2) and B (along w = (q-p)/sqrt2), with Sigma^{-1}_{qp} = (1/A - 1/B)/2
and Sigma_qq = (A+B)/2,
  J_a     = sigma^2 (1/A + 1/B),
  Gamma_a = E[ s~_q (1 - V_a'') s~_p ] = sigma^2 Sigma^{-1}_{qp} (1 + c_a exp(-Sigma_qq/2))
(from E[e^{i t.X} X X^T] = e^{-t.Sigma t/2}(Sigma - Sigma t t^T Sigma)).
Construction (squeezing e^{2r} = 1/sigma): squeezed vacuum A = sigma^2(1+sigma), B = sigma^2(1+1/sigma) (J = 1);
the same state displaced along v with a Gaussian of variance V: A = sigma^2(1+sigma) + V,
  J = 1/(1+sigma+V/sigma^2) + sigma/(1+sigma),   V = sigma^2 (1/(J - sigma/(1+sigma)) - 1 - sigma);
thermal state with nbar = 1/sigma: A = B = 2 sigma^2 (1 + nbar), J = sigma/(1+sigma), Gamma = 0.
Power checks: the main term times 1.1, and the staircase filled from the most expensive direction.
Also: the excess of the effective constant in the earlier two-mode examples (out/twomode_products.json,
out/twomode_small_hbar.json), divided by sigma.
usage: python3 sharp_gauss.py ../out/sharp_gauss.json
"""
import json, sys, os
import numpy as np
from math import sqrt, exp



def mode(A, B, c, sig):
    J = sig ** 2 * (1 / A + 1 / B)
    G = sig ** 2 * 0.5 * (1 / A - 1 / B) * (1 + c * exp(-(A + B) / 4))
    return J, G


def squeezed(sig, V=0.0):
    return sig ** 2 * (1 + sig) + V, sig ** 2 * (1 + 1 / sig)


def V_for(J, sig):
    x = J - sig / (1 + sig)
    assert 0 < x <= 1 / (1 + sig) + 1e-15, (J, sig)
    return max(0.0, sig ** 2 * (1 / x - 1 - sig))


def thermal(sig):
    nb = 1 / sig; A = 2 * sig ** 2 * (1 + nb)
    return A, A



if __name__ == "__main__":
    OUT = sys.argv[1]; OUTDIR = os.path.dirname(os.path.abspath(OUT))
    res = {"d2": [], "d3": [], "earlier_twomode_excess": []}
    # ---- d = 2, V = cos q1 + (1/2) cos q2, kappa = 1/4
    kap = 0.25
    for sig in (1e-2, 1e-3, 1e-4, 1e-5):
        for J in (2.0, 1.8, 1.5, 1.2, 1.1):
            J1, G1 = mode(*squeezed(sig), 1.0, sig)
            J2t = J - J1
            J2, G2 = mode(*squeezed(sig, V_for(J2t, sig)), 0.5, sig)
            Jt = J1 + J2; main = 1 - (G1 + G2) / Jt; bnd = kap * (Jt - 1) / Jt
            row = {"sigma": sig, "J": Jt, "J1": J1, "J2": J2, "one_minus_Gamma_over_J": main, "bound": bnd,
                   "diff_over_sigma": (main - bnd) / sig, "slack1_over_sigma": (J1 - G1) / sig,
                   "slack2_over_sigma": (J2 - G2 - kap * J2) / sig,
                   "power_1.1_broken": bool(main < 1.1 * bnd), "main_ge_bound": bool(main >= bnd)}
            res["d2"].append(row)
            print("d2 sig %.0e J %.3f  1-G/J %.6f  bound %.6f  diff/sig %.4f  1.1x broken %s" % (sig, Jt, main, bnd, row["diff_over_sigma"], row["power_1.1_broken"]))
    # ---- d = 3, V = cos q1 + (1/2) cos q2 + (1/4) cos q3: kappa_2 = 1/4, kappa_3 = 3/8 (staircase)
    k2, k3 = 0.25, 0.375
    for sig in (1e-2, 1e-3, 1e-4):
        for J in (1.2, 1.5, 1.8, 2.0, 2.2, 2.5, 3.0):
            J1, G1 = mode(*squeezed(sig), 1.0, sig)
            if J <= 2.0:            # mode 3 broad (thermal, nbar = 1/sigma, J3 = O(sigma)); mode 2 takes the rest
                J3, G3 = mode(*thermal(sig), 0.25, sig)
                J2, G2 = mode(*squeezed(sig, V_for(J - J1 - J3, sig)), 0.5, sig)
                mode3 = "thermal nbar=1/sigma"
            else:                   # mode 2 pure, mode 3 takes J - 2
                J2, G2 = mode(*squeezed(sig), 0.5, sig)
                J3, G3 = mode(*squeezed(sig, V_for(J - J1 - J2, sig)), 0.25, sig)
                mode3 = "v-mixed squeezed"
            Jt = J1 + J2 + J3
            stair = k2 * min(1, max(0, Jt - 1)) + k3 * min(1, max(0, Jt - 2))
            wrong = k3 * min(1, max(0, Jt - 1)) + k2 * min(1, max(0, Jt - 2))     # most expensive direction first
            main = 1 - (G1 + G2 + G3) / Jt; bnd = stair / Jt; thm2p = 0.25 * (Jt - 1) / Jt
            row = {"sigma": sig, "J": Jt, "J1": J1, "J2": J2, "J3": J3, "mode3": mode3,
                   "one_minus_Gamma_over_J": main, "staircase_bound": bnd, "theorem2prime_bound": thm2p,
                   "diff_over_sigma": (main - bnd) / sig, "mode3_contribution_over_sigma": (J3 - G3) / sig if J <= 2 else None,
                   "main_ge_staircase": bool(main >= bnd), "power_1.1_broken": bool(main < 1.1 * bnd),
                   "power_wrong_order_broken": bool(main < wrong / Jt)}
            res["d3"].append(row)
            print("d3 sig %.0e J %.3f  1-G/J %.6f  stair %.6f (thm2' %.6f)  diff/sig %.4f  1.1x %s  wrong-order %s"
                  % (sig, Jt, main, bnd, thm2p, row["diff_over_sigma"], row["power_1.1_broken"], row["power_wrong_order_broken"]))
    # ---- earlier two-mode examples: excess of the effective constant over kappa, per sigma
    for fn in ("twomode_products.json", "twomode_small_hbar.json"):
        p = os.path.join(OUTDIR, fn)
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        if fn == "twomode_products.json":
            for h, run in d["runs"].items():
                best = min((r for r in run["products"] if r["effective_kappa"]), key=lambda r: r["effective_kappa"])
                s = run["sigma"]; J = best["J"]
                res["earlier_twomode_excess"].append({"hbar": float(h), "sigma": s, "J": J, "kappa_eff": best["effective_kappa"],
                                          "diff_over_sigma": (best["effective_kappa"] - kap) * (J - 1) / J / s})
        else:
            for h, v in d.items():
                rows = [r for r in v["rows"] if r["valid"]]
                best = min(rows, key=lambda r: r["effective_kappa"]); s = sqrt(float(h) / 2); J = best["J"]
                res["earlier_twomode_excess"].append({"hbar": float(h), "sigma": s, "J": J, "kappa_eff": best["effective_kappa"],
                                          "diff_over_sigma": (best["effective_kappa"] - kap) * (J - 1) / J / s})
    for r in res["earlier_twomode_excess"]:
        print("two-mode hbar %.4f sigma %.4f J %.3f kappa_eff %.3f  (main - bound)/sigma %.3f" % (r["hbar"], r["sigma"], r["J"], r["kappa_eff"], r["diff_over_sigma"]))
    json.dump(res, open(OUT, "w"), indent=1)
