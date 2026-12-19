"""the counterexample family F = zeta^2 exp(alpha zeta^2/2) to an earlier claim (C1a),
and the general formula  J'(0+) = (1/hbar) (d - E_Q ||Hess_zeta ln F||_F^2).  One mode, hbar = 1.
Writes out/nearcut_family.json."""
import json, sys
import numpy as np
from math import sqrt, pi
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import husimi1d as H

hbar = 1.0
g = H.Grid(2001, 0.012)
zeta = np.conj(g.zc(hbar))            # Bargmann variable, (q - i p)/sqrt(2 hbar)


def Q_of(F, dlogF2=None):
    amp = np.exp(-np.abs(zeta) ** 2 / 2) * F
    return H.husimi_from_amp(g, hbar, amp)


def J_curve(Q, ts):
    return [float(H.J_of_Q(g, hbar, 1 / (1 + 2 * t), Q)) if t > 0 else float(H.fisher_J(g, Q, 0.5)) for t in ts]


def E_hess(Q, d2logF):
    """E_Q |(ln F)''|^2 on the grid (d2logF given in closed form)."""
    w = Q * g.h ** 2
    m = np.isfinite(d2logF)
    return float(np.sum(np.where(m, w * np.abs(d2logF) ** 2, 0)) / np.sum(w))


def K_closed(a):
    return 2 + 2 * (9 * a ** 4 - 10 * a ** 2 + 4) / (2 + a ** 2)


def Jp_closed(a):
    return (9 * a ** 2 - 2) * (1 - a ** 2) / (2 + a ** 2)


ts = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05]
out = {"table": {}, "near_alpha_star": {}, "other_multiple_zero_states": {}, "alpha_star": sqrt(2) / 3}
with np.errstate(divide="ignore", invalid="ignore"):
    for a in (0.0, 0.3, 0.5, 0.7):
        F = zeta ** 2 * np.exp(a * zeta ** 2 / 2)
        Q = Q_of(F)
        d2 = a - 2 / zeta ** 2
        Eh = E_hess(Q, d2)
        out["table"][f"zeta^2 exp({a} zeta^2/2)"] = {"J": J_curve(Q, ts), "E_hess_grid": Eh,
                                                     "E_hess_closed": (9 * a ** 4 - 10 * a ** 2 + 4) / (2 + a ** 2),
                                                     "K0_closed": K_closed(a), "Jprime_closed": Jp_closed(a)}
    F = zeta * np.exp(0.7 * zeta ** 2 / 2)
    out["table"]["zeta exp(0.7 zeta^2/2) (simple zero)"] = {"J": J_curve(Q_of(F), ts), "Jprime": "-infinity"}
    # slopes near alpha*: fit J(t) = 1 + J' t + c t^2 ln-free quadratic on small t
    tt = np.array([0.0005, 0.001, 0.002, 0.003])
    for a in (0.40, 0.44, 0.46, 0.47, 0.475, 0.48, 0.50, 0.60):
        Q = Q_of(zeta ** 2 * np.exp(a * zeta ** 2 / 2))
        J = np.array(J_curve(Q, list(tt)))
        J0 = float(H.fisher_J(g, Q, 0.5))
        A = np.vstack([tt, tt ** 2]).T
        coef = np.linalg.lstsq(A, J - J0, rcond=None)[0]
        out["near_alpha_star"][str(a)] = {"slope_fit": float(coef[0]), "Jprime_closed": Jp_closed(a),
                                          "wrong_formula_quarter": 2 - K_closed(a) / 4}
    # other states with only multiple zeros (and the general formula)
    others = {
        "Fock 2": (zeta ** 2, lambda: -2 / zeta ** 2),
        "Fock 3": (zeta ** 3, lambda: -3 / zeta ** 2),
        "Fock 5": (zeta ** 5, lambda: -5 / zeta ** 2),
        "zeta^3 exp(0.7 zeta^2/2)": (zeta ** 3 * np.exp(0.7 * zeta ** 2 / 2), lambda: 0.7 - 3 / zeta ** 2),
        "zeta^3 exp(0.9 zeta^2/2)": (zeta ** 3 * np.exp(0.9 * zeta ** 2 / 2), lambda: 0.9 - 3 / zeta ** 2),
        "(zeta^2-0.25)^2 exp(0.6 zeta^2/2)": ((zeta ** 2 - 0.25) ** 2 * np.exp(0.6 * zeta ** 2 / 2),
                                              lambda: 0.6 + 2 * (2 * (zeta ** 2 - 0.25) - 4 * zeta ** 2) / (zeta ** 2 - 0.25) ** 2),
        "(zeta^2-1)^2 exp(0.6 zeta^2/2)": ((zeta ** 2 - 1) ** 2 * np.exp(0.6 * zeta ** 2 / 2),
                                           lambda: 0.6 + 2 * (2 * (zeta ** 2 - 1) - 4 * zeta ** 2) / (zeta ** 2 - 1) ** 2),
    }
    for name, (F, d2f) in others.items():
        Q = Q_of(F)
        Eh = E_hess(Q, d2f())
        J = np.array(J_curve(Q, list(tt)))
        J0 = float(H.fisher_J(g, Q, 0.5))
        coef = np.linalg.lstsq(np.vstack([tt, tt ** 2]).T, J - J0, rcond=None)[0]
        out["other_multiple_zero_states"][name] = {"E_hess": Eh, "formula 1 - E": 1 - Eh, "slope_fit": float(coef[0]), "J0": J0}
# power checks
pc = out["near_alpha_star"]
out["power_checks"] = {
    "alpha* = 0.45 (reviewer estimate)": {"slope at 0.46": pc["0.46"]["slope_fit"], "broken": pc["0.46"]["slope_fit"] < 0},
    "multiple zeros only => J > 1": {"Fock 2 table": out["table"]["zeta^2 exp(0.0 zeta^2/2)"]["J"][1], "broken": out["table"]["zeta^2 exp(0.0 zeta^2/2)"]["J"][1] < 1},
    "wrong coefficient 1/4": {a: [v["slope_fit"], v["wrong_formula_quarter"]] for a, v in pc.items()},
}
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "out/nearcut_family.json", "w"), indent=1)
for k, v in out["table"].items():
    print(k, [round(x, 5) for x in v["J"]], {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "J"})
for k, v in out["near_alpha_star"].items():
    print("alpha", k, {kk: round(vv, 4) for kk, vv in v.items()})
for k, v in out["other_multiple_zero_states"].items():
    print(k, {kk: round(vv, 4) for kk, vv in v.items()})

# --- added: multiple zeros without the Gaussian factor (does E < 1 need squeezing?)
extra = {}
with np.errstate(divide="ignore", invalid="ignore"):
    for c in (0.3, 0.7, 1.0, 1.5, 2.5):
        F = (zeta ** 2 - c ** 2) ** 2
        d2 = 2 * (2 * (zeta ** 2 - c ** 2) - 4 * zeta ** 2) / (zeta ** 2 - c ** 2) ** 2
        Q = Q_of(F)
        extra[f"(zeta^2-{c}^2)^2"] = {"E_hess": E_hess(Q, d2), "formula 1 - E": 1 - E_hess(Q, d2)}
    for c in (0.5, 1.0, 2.0):
        F = (zeta ** 3 - c ** 3) ** 2
        d2 = 2 * (6 * zeta * (zeta ** 3 - c ** 3) - 9 * zeta ** 4) / (zeta ** 3 - c ** 3) ** 2
        Q = Q_of(F)
        extra[f"(zeta^3-{c}^3)^2"] = {"E_hess": E_hess(Q, d2), "formula 1 - E": 1 - E_hess(Q, d2)}
out["multiple_zeros_no_squeezing"] = extra
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "out/nearcut_family.json", "w"), indent=1)
for k, v in extra.items():
    print(k, {kk: round(vv, 4) for kk, vv in v.items()})
