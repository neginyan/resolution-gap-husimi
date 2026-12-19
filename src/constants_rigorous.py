"""Rigorous upper bounds for the elementary constants of the remainder theorem.

c_A = 9/8, c_B <= 2, L_{g2} = 2, c_g = 2 are proved analytically (see the proof notes);
this script checks them on grids and computes, by interval arithmetic with bisection
(mpmath.iv), rigorous upper bounds for
  c_C(theta) = sup_{0<|c|<=theta} |S(1+c) + Im c^2| / |c|^3,
  L'(theta)  = sup_{0<|c|<=theta} |grad S(1+c)| / |c|,
  L'_vec(theta) (several-component version, Sec. A of the notes),
with S(u) = Im u (1/|u| - |u|), written in the regular forms (c = rho e^{i beta}, R = |1+c|)
  (S(1+c)+Im c^2)/rho^3 = (sin b / R) [ 2 cos b (2 cos b + rho)/(R+1) - 1 ],
  d_x S / rho = -(1+rho cos b) sin b (1+R^2)/R^3,
  d_y S / rho = -(2 cos b + rho)/R - rho sin^2 b (1+R^2)/R^3.
Then the constants K_d and C_R = K_d/2 of Theorem R, in two forms:
  (old)   the structure of the earlier notes, with the proved c_g = 2;
  (new)   the refined bad-set estimate.
Writes out/constants_rigorous.json.
"""
import json, sys
import numpy as np
from math import sqrt, pi, exp, gamma
from mpmath import iv, mpf
from scipy.optimize import minimize_scalar

iv.prec = 60


def F_cC(rho, b):
    R = iv.sqrt((1 + rho * iv.cos(b)) ** 2 + (rho * iv.sin(b)) ** 2)
    v = iv.sin(b) / R * (2 * iv.cos(b) * (2 * iv.cos(b) + rho) / (R + 1) - 1)
    return abs(v)


def F_Lp(rho, b):
    c, s = iv.cos(b), iv.sin(b)
    R = iv.sqrt((1 + rho * c) ** 2 + (rho * iv.sin(b)) ** 2)
    gx = -(1 + rho * c) * s * (1 + R ** 2) / R ** 3
    gy = -(2 * c + rho) / R - rho * s ** 2 * (1 + R ** 2) / R ** 3
    return iv.sqrt(gx ** 2 + gy ** 2)


def F_Lvec_extra(rho, b):
    """the s = 0 end of the several-component gradient: |2 cos b + rho| / R"""
    c = iv.cos(b)
    R = iv.sqrt((1 + rho * c) ** 2 + (rho * iv.sin(b)) ** 2)
    return abs(2 * c + rho) / R


def sup_bb(F, theta, n0=24, tol=1e-4, maxit=200000):
    """rigorous upper bound of sup F over [0,theta] x [0, 2 pi] by bisection."""
    boxes = []
    for i in range(n0):
        for j in range(n0):
            boxes.append((theta * i / n0, theta * (i + 1) / n0, 2 * pi * j / n0, 2 * pi * (j + 1) / n0))
    lower = 0.0
    best_upper = []
    it = 0
    import heapq
    heap = []
    for bx in boxes:
        v = F(iv.mpf([bx[0], bx[1]]), iv.mpf([bx[2], bx[3]]))
        heapq.heappush(heap, (-float(v.b), bx))
        mid = F(iv.mpf((bx[0] + bx[1]) / 2), iv.mpf((bx[2] + bx[3]) / 2))
        lower = max(lower, float(mid.a))
    while heap and it < maxit:
        negub, bx = heapq.heappop(heap)
        ub = -negub
        if ub - lower <= tol * max(1, lower):
            heapq.heappush(heap, (negub, bx))
            break
        it += 1
        r0, r1, b0, b1 = bx
        rm, bm = (r0 + r1) / 2, (b0 + b1) / 2
        for sub in ((r0, rm, b0, bm), (rm, r1, b0, bm), (r0, rm, bm, b1), (rm, r1, bm, b1)):
            v = F(iv.mpf([sub[0], sub[1]]), iv.mpf([sub[2], sub[3]]))
            mid = F(iv.mpf((sub[0] + sub[1]) / 2), iv.mpf((sub[2] + sub[3]) / 2))
            lower = max(lower, float(mid.a))
            if float(v.b) > lower:
                heapq.heappush(heap, (-float(v.b), sub))
    upper = -heap[0][0] if heap else lower
    return upper, lower, it


out = {}
# ---- analytic constants, grid checks
v = np.linspace(1e-4, 30, 300001)
ratio_A = 1 + 3 * (np.sinh(v) - v) / (4 * np.sinh(v) ** 3)
out["c_A"] = {"proved": 9 / 8, "grid_max": float(ratio_A.max())}
r = np.concatenate([np.linspace(0, 5, 2001), np.logspace(0.7, 3, 300)])[:, None]
x = np.linspace(0, 2, 2001)[None, :]
lhs = np.abs(1 - r ** 3) * x
rhs = ((1 - r) ** 2 + 2 * r * x) ** 1.5
out["c_B"] = {"proved_upper": 2.0, "grid_max_ratio": float(np.max(lhs / np.maximum(rhs, 1e-300)))}
s = np.linspace(0, 1, 100001)
out["L_g2"] = {"proved": 2.0, "grid_max": float(np.max((3 * s + np.sqrt(4 - 3 * s ** 2)) / 2))}
rr = np.concatenate([np.linspace(0, 3, 3001), np.logspace(0.5, 3, 300)])[:, None]
cc = np.cos(np.linspace(0, pi, 4001))[None, :]
with np.errstate(invalid='ignore', divide='ignore'):
    fcg = ((1 - cc) ** 2 + (1 - cc ** 2) * (1 - rr) ** 2) / (1 + rr ** 2 - 2 * rr * cc) ** 2
out["c_g"] = {"proved": 2.0, "grid_max": float(np.sqrt(np.nanmax(fcg))), "note": "supremum 2, approached as u'+rho -> 0"}

# ---- interval bounds
e3 = 2 * sqrt(2 / pi)
cA, cB, Lg2, cg = 9 / 8, 2.0, 2.0, 2.0
cache = {}
def rig(theta):
    if theta not in cache:
        uC, lC, _ = sup_bb(F_cC, theta)
        uL, lL, _ = sup_bb(F_Lp, theta)
        uE, lE, _ = sup_bb(F_Lvec_extra, theta)
        cache[theta] = {"c_C_upper": uC, "c_C_lower": lC, "L'_upper": uL, "L'_lower": lL,
                        "L'_vec_extra_upper": uE, "L'_vec_upper": max(uL, uE)}
    return cache[theta]


def Cd(d):
    kap = 2 * d ** d * exp(-d) / gamma(d)
    f = lambda a: 2 * sqrt(1 + a) * ((1 + a) / a) ** (d / 2) * (0.5 * a * kap * ((1 + a) / a) ** (d / 2) + d)
    res = minimize_scalar(f, bounds=(0.05, 20), method="bounded")
    return float(res.fun)


def K_old(M3, theta, delta, cst):
    beta = theta ** -3 + (1 + delta) * (1 + 1 / theta) ** 2 / theta + 1 / theta
    return (M3 * ((8 / 27) * cA + cB + max(cst["c_C_upper"], beta)) + sqrt(3) / 2 * cst["L'_vec_upper"]
            + e3 * max(0.5 * Lg2 + cg / (1 - theta) ** 2, 1 + 1 / delta))


def K_new(M3, theta, cst):
    """refined bad set (notes, Sec. C3): sum of good- and bad-set bounds."""
    good = (sqrt(3) / 2) * cst["L'_vec_upper"] + e3 * (0.5 * Lg2 + cg / (1 - theta) ** 2)
    bad = 2 * sqrt(e3 * M3 / theta ** 3) + sqrt(3) + e3
    cub = M3 * max(cst["c_C_upper"], 2 / theta ** 2 + 2 / theta)
    return M3 * ((8 / 27) * cA + cB) + cub + good + bad


thetas = [0.45, 0.5, 0.55, 0.6, 0.65, 0.675, 0.7, 0.75, 0.8]
for th in thetas:
    rig(th)
    print(th, cache[th], flush=True)
out["interval_bounds"] = {str(k): v for k, v in cache.items()}
fin = {}
for d in (1, 2, 3):
    C = Cd(d)
    bo = min(((K_old(C, th, de, cache[th]), th, de) for th in thetas for de in (0.1, 0.2, 0.3, 0.5, 0.8, 1.2)))
    bn = min(((K_new(C, th, cache[th]), th) for th in thetas))
    fin[f"d={d}"] = {"C_d": C, "K_d_old_structure_proved_constants": bo[0], "theta_old": bo[1], "delta_old": bo[2],
                     "C_R_old": bo[0] / 2, "K_d_refined": bn[0], "theta_refined": bn[1], "C_R_refined": bn[0] / 2}
out["final"] = fin
out["earlier_reported"] = {"C_R(1)": 68.1, "C_R(2)": 154.9, "C_R(3)": 268.2}
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "out/constants_rigorous.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("c_A", "c_B", "L_g2", "c_g", "final")}, indent=1))
