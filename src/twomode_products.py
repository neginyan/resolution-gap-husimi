"""sharpness of Theorem 2' (all density operators, eta = 1, d = 2) on product states.
V = cos q1 + (1/2) cos q2 (separated, condition (W)); sup|S_22| = 3/4, kappa_perp = 1/4.
For a separated potential and a product state, N, J, Gamma_lin and the Wehrl entropy are sums over the modes,
so each mode is computed alone from the Schroedinger equation (qdyn1d).
Writes out/twomode_products.json."""
import json, sys
import numpy as np
from math import pi, sqrt, e, log, cosh, tanh
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import qdyn1d as D

OUT = sys.argv[1]
# the constant of Theorem R for d = 2, rounded up (out/constants_safe.json), and m_3 of V = cos q1 + cos(q2)/2
import os
CR2 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out", "constants_safe.json")))["d"]["2"]["C_R_disp"]
M3 = 1.5
KAP = 0.25


def squeezed(G, q0, p0, r):
    """pure Gaussian, narrow along v = (q+p)/sqrt2 for r > 0 (Wigner Var_v = (hbar/2) e^{-2r})."""
    h = G.hbar; x = G.x - q0
    a = 1 / cosh(2 * r) + 1j * tanh(2 * r)
    return np.exp(-a * x ** 2 / (2 * h) + 1j * p0 * x / h)


def line_mixture(G, r, s, direction, width):
    """squeezed states (parameter r) displaced along direction (unit 2-vector) by d ~ N(0, s^2), uniform quadrature
    with spacing <= 0.4 * width (width = Wigner width of the state along that direction), range +-4.5 s."""
    if s == 0:
        return [(squeezed(G, 0, 0, r), 1.0)]
    h = 0.4 * width; n = int(np.ceil(4.5 * s / h)); d = np.arange(-n, n + 1) * (4.5 * s / n)
    w = np.exp(-d ** 2 / (2 * s * s)); w = w / w.sum()
    return [(squeezed(G, di * direction[0], di * direction[1], r), wi) for di, wi in zip(d, w) if wi > 1e-12]


def thermal(G, nbar):
    """exact thermal state sum (1-x) x^n |n><n| (Hermite functions), truncated at weight 1e-10."""
    h = G.hbar; xi = G.x / sqrt(h); x = nbar / (1 + nbar)
    nmax = int(np.ceil(np.log(1e-10) / np.log(x))) if nbar > 0 else 0
    out = []; f0 = np.exp(-xi ** 2 / 2); fm = None; f = f0
    for n in range(nmax + 1):
        out.append((f.copy(), (1 - x) * x ** n))
        fn = sqrt(2 / (n + 1)) * xi * f - (sqrt(n / (n + 1)) * fm if fm is not None else 0)
        fm, f = f, fn
    return out


def mode_stats(hbar, Vfun, V2fun, comps, G):
    """comps: list of (psi, weight).  Returns N, J, Gamma_lin, Wehrl entropy S (eta = 1)."""
    psis = [c[0] for c in comps]; ws = [c[1] for c in comps]
    Q, dQ = D.husimi_and_rate(G, psis, ws, Vfun)
    mass = Q.sum() * G.area()
    r = D.production(G, Q, dQ, 1.0)
    rho, m = r["rho"], r["mask"]
    Gam = r["s2"] * np.sum(rho * r["sq"] * (1 - V2fun(G.Qg)) * r["sp"]) * G.area()
    S = -np.sum(np.where(m, rho * np.log(np.where(m, rho, 1)), 0)) * G.area()
    return {"N": float(r["N"]), "J": float(r["J"]), "Gamma_lin": float(Gam), "S_W": float(S), "mass_on_grid": float(mass)}


V1 = lambda x: np.cos(x); V1pp = lambda x: -np.cos(x)
V2 = lambda x: 0.5 * np.cos(x); V2pp = lambda x: -0.5 * np.cos(x)
VDIR = (1 / sqrt(2), 1 / sqrt(2)); WDIR = (1 / sqrt(2), -1 / sqrt(2))
res = {"potential": "cos q1 + 0.5 cos q2", "kappa_perp": KAP, "runs": {}}
for hbar in (0.1, 0.05):
    G = D.PhaseGrid(hbar, nx=1024, dx=0.016, pmax=4.0)
    sig = sqrt(hbar / 2); wnar = sqrt(hbar / 2)
    lieb = log(2 * pi * e * hbar)
    run = {"sigma": sig, "mode1": {}, "mode2": {}, "products": []}
    def put(tab, name, comps, V, Vpp):
        st = mode_stats(hbar, V, Vpp, comps, G); st["R"] = st["N"] / st["J"]; st["Gamma_over_J"] = st["Gamma_lin"] / st["J"]
        st["n_components"] = len(comps)
        st["valid"] = bool(st["J"] <= 1.001 and st["mass_on_grid"] > 0.999)   # Prop. 1.1: J <= 1 for one mode at eta = 1
        tab[name] = st
        print(hbar, name, {k: round(v, 5) for k, v in st.items()}, flush=True)
    best = None
    for r1 in (0.9, 1.2, 1.5, 1.8):
        put(run["mode1"], "M1 pure squeezed r=%.1f" % r1, [(squeezed(G, 0, 0, r1), 1.0)], V1, V1pp)
        st = run["mode1"]["M1 pure squeezed r=%.1f" % r1]
        if st["valid"] and (best is None or st["R"] > run["mode1"][best]["R"]):
            best = "M1 pure squeezed r=%.1f" % r1
    for lam in (0.5, 2.0, 8.0):        # J <= 1 side: squeezed (narrow along v) mixed along w
        put(run["mode1"], "M1 w-mixed squeezed r=1.5 lam=%g" % lam,
            line_mixture(G, 1.5, sqrt(lam * hbar), WDIR, wnar * np.exp(1.5)), V1, V1pp)
    for lam in (0.1, 0.3):            # J <= 1 side: squeezed mixed along v (J_1 < 1, R_1 still large)
        put(run["mode1"], "M1 v-mixed squeezed r=1.5 lam=%g" % lam,
            line_mixture(G, 1.5, sqrt(lam * hbar), VDIR, wnar * np.exp(-1.5)), V1, V1pp)
    for nbar in (1.0, 4.0):
        put(run["mode1"], "M1 thermal nbar=%g" % nbar, thermal(G, nbar), V1, V1pp)
    r2 = 1.0
    for lam in (0.0, 0.5, 2.0, 6.0):   # family 1: mixed along v2 (J2 from 1 down)
        put(run["mode2"], "F1 v-mixed squeezed lam=%g" % lam, line_mixture(G, r2, sqrt(lam * hbar), VDIR, wnar * np.exp(-r2)), V2, V2pp)
    for nbar in (0.25, 1.0, 4.0, 9.0):  # family 2: thermal (starting point)
        put(run["mode2"], "F2 thermal nbar=%g" % nbar, thermal(G, nbar), V2, V2pp)
    for lam in (0.5, 2.0, 6.0):         # family 3: mixed along w2 (Gamma_2/J_2 rises towards 3/4)
        put(run["mode2"], "F3 w-mixed squeezed lam=%g" % lam, line_mixture(G, r2, sqrt(lam * hbar), WDIR, wnar * np.exp(r2)), V2, V2pp)
    pairs = [(best, k2) for k2 in run["mode2"]]
    pairs += [(k1, k2) for k1 in run["mode1"] if ("mixed" in k1) for k2 in ("F2 thermal nbar=4", "F2 thermal nbar=9")]
    pairs += [("M1 thermal nbar=1", "F2 thermal nbar=1"), ("M1 thermal nbar=4", "F2 thermal nbar=4"), ("M1 thermal nbar=1", "F2 thermal nbar=4")]
    pairs = [(a, b) for a, b in pairs if run["mode1"][a]["valid"] and run["mode2"][b]["valid"]]
    run["excluded_invalid"] = [k for t in ("mode1", "mode2") for k, v in run[t].items() if not v["valid"]]
    run["transverse_power_check"] = {k: {"Gamma2_over_J2": v["Gamma_over_J"], "bound_3/4": 0.75,
                                         "doubled_kappa_bound_1/2_broken": bool(v["Gamma_over_J"] > 0.5)}
                                     for k, v in run["mode2"].items() if v["valid"]}
    for k1, k2 in pairs:
        a, b = run["mode1"][k1], run["mode2"][k2]
        J = a["J"] + b["J"]; N = a["N"] + b["N"]; Gl = a["Gamma_lin"] + b["Gamma_lin"]
        dS = a["S_W"] + b["S_W"] - 2 * lieb
        main = 1 - Gl / J; bnd = KAP * (J - 1) / J
        row = {"mode1": k1, "mode2": k2, "J": J, "J_e1": a["J"], "R": N / J, "one_minus_R": 1 - N / J,
               "main_one_minus_Gamma_lin_over_J": main, "bound_main": bnd,
               "effective_kappa": main * J / (J - 1) if J > 1.001 else None,
               "slack_mode1": a["J"] - a["Gamma_lin"], "slack_mode2": b["J"] - b["Gamma_lin"] - KAP * b["J"],
               "remainder_over_sigma": (N - Gl) / sig,
               "theorem_2prime_holds_with_C_R": (1 - N / J) >= bnd - CR2 * M3 * sig / J,
               "power_2kappa_broken": main < 2 * KAP * (J - 1) / J,
               "power_Je1_0.9_broken": main < KAP * (J - 0.9) / J,
               "Delta_S_W": dS, "cor_bound_J": 2 * np.exp(-dS / 2), "cor_holds": J >= 2 * np.exp(-dS / 2) - 1e-6,
               "power_cor_strong_broken": J < 2 * np.exp(-dS / 4)}
        row = {k: (float(v) if isinstance(v, (np.floating, float)) else (bool(v) if isinstance(v, (np.bool_, bool)) else v)) for k, v in row.items()}
        run["products"].append(row)
        print("%-30s x %-28s J %.4f R %.4f main %.4f >= %.4f eff.k %s slack1 %.3f slack2 %.3f rem/s %+.4f dS %.3f 2e^-dS/2 %.4f P2k %s Pcor %s"
              % (k1, k2, J, row["R"], main, bnd, "%.3f" % row["effective_kappa"] if row["effective_kappa"] else "-",
                 row["slack_mode1"], row["slack_mode2"], row["remainder_over_sigma"], dS, row["cor_bound_J"],
                 row["power_2kappa_broken"], row["power_cor_strong_broken"]), flush=True)
    res["runs"][str(hbar)] = run
json.dump(res, open(OUT, "w"), indent=1)
