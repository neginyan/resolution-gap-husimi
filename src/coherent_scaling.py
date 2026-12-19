"""Power check for Task B: two coherent states at q = pi/2 (largest third derivative of cos q),
separated along p by 2 sigma.  As sigma -> 0 (eta = 1, 0.5), the remainder N_Q - N_cl - E_Moy
stays of order sigma^2 sqrt(J), while N_Q - N_cl (E_Moy dropped) is of order sigma: the ratio
to the sigma^2 sqrt(J) bound grows like 1/sigma and the false claim is broken.
Uses the two-point formula (checked against the Schroedinger equation in coherent_mixtures.py).
Writes out/coherent_scaling.json."""
import json, sys
import numpy as np
from math import pi, sqrt, cosh
here = __file__.rsplit("/", 1)[0]
sys.path.insert(0, here)
ns = {"__file__": here + "/coherent_mixtures.py"}
exec(open(here + "/coherent_mixtures.py").read().split("def run(")[0], ns)
closed_forms = ns["closed_forms"]
rows = []
for eta in (1.0, 0.5):
    for hbar in (0.2, 0.1, 0.05, 0.025, 0.0125, 0.00625, 0.0015625, 0.000390625):
        sig2 = hbar / (2 * eta); sig = sqrt(sig2)
        n = max(1, int(round((hbar / 2) / (sig / 8)))); hstep = (hbar / 2) / n
        half = 12 * sig
        xq = np.arange(pi / 2 - half, pi / 2 + half + 1e-12, hstep); xp = np.arange(-half, half + 2 * sig + 1e-12, hstep)
        Qg, Pg = np.meshgrid(xq, xp, indexing="ij")
        cen = [(pi / 2, 0.0), (pi / 2, 2 * sig)]; w = [0.7, 0.3]
        rho, rq, rp, rpp, pW, K1 = closed_forms(cen, w, hbar, sig2, (Qg, Pg))
        dA = hstep ** 2
        m = rho > 1e-300
        sq = np.where(m, rq / np.where(m, rho, 1), 0); spp = np.where(m, rp / np.where(m, rho, 1), 0)
        J = sig2 * np.sum(rho * (sq ** 2 + spp ** 2)) * dA
        N_cl = np.sum(sq * pW) * dA + np.sum(spp * np.imag(K1)) * dA
        sh = n
        lr = np.log(np.maximum(rho, 1e-300)); Dlog = np.zeros_like(rho)
        Dlog[:, sh:-sh] = lr[:, 2 * sh:] - lr[:, :-2 * sh]
        NV = 2 * np.real(-(1j / hbar) * 0.5 * np.sum(K1 * Dlog) * dA)
        NQ = np.sum(sq * pW) * dA + NV
        Wpp = sig2 * np.where(m, rpp / np.where(m, rho, 1), 0)
        EM = (eta ** 2 * sig2 / 6) * np.sum(rho * np.sin(Qg) * spp * Wpp) * dA
        unit = sig2 * sqrt(J)
        bound = ((sqrt(2) / 6) * eta ** 2 * sig2 + eta ** 4 * sqrt(cosh(1) / 600) * sig2 * sig) * sqrt(J)
        rows.append({"eta": eta, "hbar": hbar, "sigma": sig, "J": float(J), "E_Moy": float(EM),
                     "remainder/(sigma^2 sqrt J)": float((NQ - N_cl - EM) / unit),
                     "(N_Q - N_cl)/(sigma^2 sqrt J)": float((NQ - N_cl) / unit),
                     "remainder/bound": float(abs(NQ - N_cl - EM) / bound), "(N_Q-N_cl)/bound": float(abs(NQ - N_cl) / bound)})
        print(rows[-1], flush=True)
json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else "out/coherent_scaling.json", "w"), indent=1)
