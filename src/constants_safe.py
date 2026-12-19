"""Constants of Theorem R, Theorem 2, Theorem 2' and Theorem B, rounded on the safe side.

Upper-bound constants (C_d, K_d, C_R, C_B) are rounded UP at the displayed digit; the end of a range of
validity (sigma_0) is rounded DOWN.  K_d combines the good and the bad sets of the proof of Theorem R by a
maximum (they are disjoint):
  K_d = C_d [ (8/27) c_A + c_B + max(c_C, 2/th^2 + 2/th) ] + (sqrt3/2) max(L', 2)
        + e3 max(L_g2/2 + c_g/(1-th)^2, 1) + 2 sqrt(e3 C_d / th^3),    C_R = K_d / 2,
with the interval upper bounds of c_C(th), L'(th) from constants_rigorous.py (out/constants_rigorous.json).
usage: python3 constants_safe.py ../out/constants_rigorous.json ../out/constants_safe.json
"""
import json, sys
from math import sqrt, pi, exp, gamma, ceil, floor
from scipy.optimize import minimize_scalar

cst = json.load(open(sys.argv[1]))["interval_bounds"]
cA, cB, Lg2, cg = 9 / 8, 2.0, 2.0, 2.0
e3 = 2 * sqrt(2 / pi)


def up(x, nd):
    return ceil(x * 10 ** nd) / 10 ** nd


def down(x, nd):
    return floor(x * 10 ** nd) / 10 ** nd


def Cd(d):
    kap = 2 * d ** d * exp(-d) / gamma(d)
    f = lambda a: 2 * sqrt(1 + a) * ((1 + a) / a) ** (d / 2) * (0.5 * a * kap * ((1 + a) / a) ** (d / 2) + d)
    r = minimize_scalar(f, bounds=(0.05, 20), method="bounded")
    return float(f(r.x)), float(r.x)      # any a gives a valid constant; f at the optimizer


def K(C, th, c):
    return (C * ((8 / 27) * cA + cB) + C * max(c["c_C_upper"], 2 / th ** 2 + 2 / th) + 2 * sqrt(e3 * C / th ** 3)
            + (sqrt(3) / 2) * max(c["L'_vec_upper"], 2) + e3 * max(0.5 * Lg2 + cg / (1 - th) ** 2, 1))


out = {"rule": "upper-bound constants rounded up, ends of ranges of validity rounded down", "d": {}}
for d in (1, 2, 3):
    C, a = Cd(d)
    Ks = {t: K(C, float(t), c) for t, c in cst.items()}
    tb = min(Ks, key=Ks.get)
    Kd = Ks[tb]
    out["d"][str(d)] = {"C_d": C, "a_opt": a, "theta": float(tb), "K_d": Kd, "C_R": Kd / 2,
                        "C_d_disp": up(C, 3), "K_d_disp": up(Kd, 2), "C_R_disp": up(Kd / 2, 2)}
# example V = cos q1, d = 2: kappa = 1/2 (C_perp = 1), m3 = m4 = 1
CR2 = out["d"]["2"]["C_R_disp"]                     # use the displayed (rounded-up) C_R
sig0 = 0.5 * 1 / (2 * CR2 * 1)
CB = 2 + 0.5 * 1 + CR2 * 1 + 1 * 1
out["example_cos_q1_d2"] = {"kappa": 0.5, "m3": 1, "m4": 1,
                            "sigma0": sig0, "sigma0_disp": down(sig0, 6), "C_B": CB, "C_B_disp": up(CB, 2)}
# elementary constants as displayed in the paper (upper bounds rounded up)
c65 = cst["0.65"]
out["elementary"] = {"e3": e3, "e3_disp": up(e3, 3), "c_C_disp": up(max(c["c_C_upper"] for c in cst.values()), 4),
                     "Lprime_disp": {t: up(c["L'_vec_upper"], 4) for t, c in cst.items()},
                     "m2": 2 ** 1.5 * gamma(2.5), "m2_disp": up(2 ** 1.5 * gamma(2.5), 3)}
# the check: every displayed upper constant is >= the computed value, every displayed end of range <= it
chk = []
for d, v in out["d"].items():
    chk += [v["C_d_disp"] >= v["C_d"], v["K_d_disp"] >= v["K_d"], v["C_R_disp"] >= v["C_R"]]
e = out["example_cos_q1_d2"]
chk += [e["C_B_disp"] >= e["C_B"], e["sigma0_disp"] <= 0.5 / (2 * out["d"]["2"]["C_R"])]
out["safe_rounding_ok"] = all(chk)
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[2], "w"), indent=1)
