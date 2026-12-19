"""Added after the main run of nearcut_family.py: slope check for two states (zeta^2 - c^2)^2 with no
Gaussian (squeezing) factor, one with E > 1 (c = 1) and one with E < 1 (c = 2.5).
Compares the fitted slope of J(t) at t -> 0+ with 1 - E.  Writes out/nearcut_unsqueezed.json."""
import json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
exec(open(__file__.rsplit("/", 1)[0] + "/nearcut_family.py").read().split("ts = [0.0")[0])
res = {}
tf = [5e-4, 1e-3, 2e-3, 3e-3]
with np.errstate(divide="ignore", invalid="ignore"):
    for c in (1.0, 2.5):
        F = (zeta ** 2 - c ** 2) ** 2
        d2 = 2 * (2 * (zeta ** 2 - c ** 2) - 4 * zeta ** 2) / (zeta ** 2 - c ** 2) ** 2
        Q = Q_of(F)
        Eh = E_hess(Q, d2)
        Js = J_curve(Q, [0.0] + tf)
        A = np.array([[t, t * t] for t in tf]); y = np.array(Js[1:]) - Js[0]
        coef = np.linalg.lstsq(A, y, rcond=None)[0]
        res[f"(zeta^2-{c}^2)^2"] = {"E_hess": Eh, "1 - E": 1 - Eh, "slope_fit": float(coef[0]), "J0": Js[0]}
        print(c, res[f"(zeta^2-{c}^2)^2"])
json.dump(res, open(sys.argv[1], "w"), indent=1)
