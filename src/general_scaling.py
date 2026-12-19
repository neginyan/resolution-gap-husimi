"""Scaling of the remainder N - Gamma_lin - E2 - EMoy as sigma -> 0, general (also non-Gaussian) states,
eta < 1.  (For V = cos(3q) the asymptotic regime needs sigma*k << 1, about sigma*k < 0.05: see the
classical check in the report.)  Power check: dropping E2 makes remainder/(sigma^2 sqrt J) grow like 1/sigma.
Writes out/general_scaling.json."""
import json, sys
import numpy as np
from math import sqrt
here = __file__.rsplit("/", 1)[0]
sys.path.insert(0, here)
import qdyn1d as D
src = open(here + "/twopoint_general.py").read()
ns = {"__file__": here + "/twopoint_general.py"}
exec(src.split("states = {")[0], ns)
gauss = ns["gauss"]
def run(hbar, eta, k, psi_fun):
    nx = int(round(12.0 / (0.12 * sqrt(hbar)) / 2)) * 2
    G = D.PhaseGrid(hbar, nx=max(768, nx), dx=12.0 / max(768, nx), pmax=3.0)
    psi = psi_fun(G.x)
    QV, dQV = D.husimi_and_rate(G, [psi], [1.0], lambda xx: np.cos(k * xx))
    r = D.production(G, QV, dQV, eta)
    rho, sq, sp, s2 = r["rho"], r["sq"], r["sp"], r["s2"]
    A = G.area(); sig = sqrt(s2); m = r["mask"]
    Wqq = s2 * G.d(G.d(rho, 0), 0) / np.where(m, rho, 1); Wpp = s2 * G.d(G.d(rho, 1), 1) / np.where(m, rho, 1)
    E = lambda f: float(np.sum(np.where(m, rho * f, 0)) * A)
    V3 = k ** 3 * np.sin(k * G.Qg)
    Gam = E(s2 * sq * sp * (1 + k ** 2 * np.cos(k * G.Qg)))
    E2 = -(sig / 2) * E(sig * sp * V3 * Wqq); EM = (eta ** 2 * sig / 6) * E(sig * sp * V3 * Wpp)
    rem = r["N"] - Gam - E2 - EM; unit = sig ** 2 * sqrt(r["J"])
    return {"hbar": hbar, "sigma": sig, "sigma*k": sig * k, "J": r["J"], "N": r["N"], "Gamma": Gam, "E2": E2, "EMoy": EM,
            "rem/(s^2 sqrtJ)": rem / unit, "noE2/(s^2 sqrtJ)": (rem + E2) / unit, "noEMoy/(s^2 sqrtJ)": (rem + EM) / unit,
            "rem/sigma": rem / sig, "(N-Gamma)/sigma": (r["N"] - Gam) / sig}
rows = []
st = {"squeezed at q=1.2": lambda h: gauss(0.3 + 0.6j, 1.2, 0.1, h),
      "one-zero squeezed state at q=1.2": lambda h: gauss(0.6 + 0.3j, 1.2, 0.2, h, lambda x: (x - 1.2 + 0.3j * sqrt(h / 2))),
      "asymmetric two-packet superposition": lambda h: (lambda x, h=h: gauss(1.0, 1.2 - sqrt(h / 2), 0.5 * sqrt(h / 2), h)(x)
                                                        + 0.6 * gauss(1.0, 1.2 + sqrt(h / 2), -0.5 * sqrt(h / 2), h)(x))}
for eta in (0.7, 0.4):
  for name, sf in st.items():
    for hbar in (0.05, 0.025, 0.0125, 0.00625, 0.003125):
        r = run(hbar, eta, 1, sf(hbar)); r["state"] = name; r["eta"] = eta; rows.append(r)
        print(eta, name[:12], hbar, "sigma %.4f rem/(s2 sqrtJ) %.3f noE2 %.3f noEMoy %.3f" % (r["sigma"], r["rem/(s^2 sqrtJ)"], r["noE2/(s^2 sqrtJ)"], r["noEMoy/(s^2 sqrtJ)"]), flush=True)
json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else "out/general_scaling.json", "w"), indent=1)
