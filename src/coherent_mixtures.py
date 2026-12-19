"""coherent-state mixtures, Theorem 3.  One mode, V(q) = cos q
(mu_V = (delta_1 + delta_-1)/2, m_n = 1), resolution sigma, eta = hbar/(2 sigma^2).
W = sum_i w_i gamma_{hbar/2}(z - z_i) >= 0,  rho = W * gamma_{sigma^2} (closed form).
Checked:
 (1) the exact two-point form  N_V = -(i/hbar) int dmu(k) int K_0(z) ln(rho(z+eta_k/2)/rho(z-eta_k/2)) dz,
     K_0 = (e^{ikq} W) * gamma_{sigma^2} (closed form), against the Schroedinger equation (qdyn1d);
 (2) N_Q - N_cl - E_Moy  against the proved bound  [(sqrt2/6) eta^2 m_4 sigma^2 + eta^4 sqrt(cosh 1/600) m_5 sigma^3] sqrt(J),
     N_cl = E[s(Y).f(X)] (classical Liouville for the state W at resolution sigma, closed form),
     E_Moy = (eta^2 sigma^2/6) E[V'''(Y_q) s_p W~_pp],  W~ = sigma^2 d_p^2 rho / rho;
 (3) power check: |N_Q - N_cl| (E_Moy dropped) against the same sigma^2 sqrt(J) bound.
Writes out/coherent_mixtures.json."""
import json, sys
import numpy as np
from math import pi, sqrt, cosh
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import qdyn1d as D


def closed_forms(centres, w, hbar, sig2, Z):
    """rho, grad rho, d_p^2 rho, (pW)*gamma, K_0 for k = +-1 on the grid Z = (Qg, Pg)."""
    Qg, Pg = Z
    s1 = hbar / 2; sp2 = sig2 + s1
    v = s1 * sig2 / sp2
    rho = 0; rq = 0; rp = 0; rpp = 0; pW = 0; K1 = 0
    for (q0, p0), wi in zip(centres, w):
        dq_, dp_ = Qg - q0, Pg - p0
        g = wi * np.exp(-(dq_ ** 2 + dp_ ** 2) / (2 * sp2)) / (2 * pi * sp2)
        rho = rho + g
        rq = rq - g * dq_ / sp2; rp = rp - g * dp_ / sp2
        rpp = rpp + g * (dp_ ** 2 / sp2 ** 2 - 1 / sp2)
        mq = (sig2 * q0 + s1 * Qg) / sp2; mp = (sig2 * p0 + s1 * Pg) / sp2
        pW = pW + g * mp
        K1 = K1 + g * np.exp(1j * mq - v / 2)          # k = +1
    return rho, rq, rp, rpp, pW, K1


def run(centres, w, hbar, eta, label, half=4.2, hstep=None):
    sig2 = hbar / (2 * eta); sig = sqrt(sig2)
    hstep = hstep or sig / 10
    x = np.arange(-half, half + 1e-12, hstep)
    Qg, Pg = np.meshgrid(x, x, indexing="ij")
    dA = hstep ** 2
    rho, rq, rp, rpp, pW, K1 = closed_forms(centres, w, hbar, sig2, (Qg, Pg))
    m = rho > 1e-300
    sq = np.where(m, rq / np.where(m, rho, 1), 0); spp = np.where(m, rp / np.where(m, rho, 1), 0)
    J = sig2 * np.sum(rho * (sq ** 2 + spp ** 2)) * dA
    # classical N for the state W at resolution sigma:  E[s_q p_X + s_p sin X_q]
    N_cl = np.sum(sq * pW) * dA + np.sum(spp * np.imag(K1)) * dA
    # quantum: kinetic part is the same; potential part by the two-point formula, k = +-1, |dmu| = 1/2 each
    sh = int(round(hbar / 2 / hstep))
    assert abs(sh * hstep - hbar / 2) < 1e-9 * hbar, "grid step must divide hbar/2"
    lr = np.log(np.maximum(rho, 1e-300))
    Dlog = np.zeros_like(rho)                      # ln rho(q, p + hbar/2) - ln rho(q, p - hbar/2)
    Dlog[:, sh:-sh] = lr[:, 2 * sh:] - lr[:, :-2 * sh]
    # k = +1:  -(i/hbar) * (1/2) * int K1 Dlog ;  k = -1: K_{-1} = conj(K1), shift reversed -> -Dlog
    NV = 2 * np.real(-(1j / hbar) * 0.5 * np.sum(K1 * Dlog) * dA)
    N_Q_two_point = np.sum(sq * pW) * dA + NV
    # Schroedinger (independent)
    G = D.PhaseGrid(hbar, nx=1024 if hbar < 0.08 else 768, dx=0.0125 if hbar < 0.08 else 0.016, pmax=4.5)
    psis = [np.exp(-(G.x - q0) ** 2 / (2 * hbar) + 1j * p0 * (G.x - q0) / hbar) for q0, p0 in centres]
    Qd, dQd = D.husimi_and_rate(G, psis, list(w), lambda xx: np.cos(xx))
    N_schr = D.production(G, Qd, dQd, eta)["N"]
    Wpp = sig2 * np.where(m, rpp / np.where(m, rho, 1), 0)
    E_Moy = (eta ** 2 * sig2 / 6) * np.sum(rho * np.sin(Qg) * spp * Wpp) * dA
    bound = ((sqrt(2) / 6) * eta ** 2 * sig2 + eta ** 4 * sqrt(cosh(1) / 600) * sig2 * sig) * sqrt(J)
    rem = N_Q_two_point - N_cl - E_Moy
    return {"label": label, "hbar": hbar, "eta": eta, "sigma": sig, "J": float(J),
            "N_Q_two_point": float(N_Q_two_point), "N_Q_schroedinger": float(N_schr), "N_cl": float(N_cl),
            "E_Moy": float(E_Moy), "remainder": float(rem), "bound": float(bound),
            "ratio_rem_to_bound": float(abs(rem) / bound),
            "power_check |N_Q - N_cl| / bound": float(abs(N_Q_two_point - N_cl) / bound)}


rng = np.random.default_rng(3)
configs = {
    "one coherent state at (0.3,-0.2)": ([(0.3, -0.2)], [1.0]),
    "three coherent states": ([(0.4, 0.1), (-0.5, 0.3), (0.1, -0.6)], [0.5, 0.3, 0.2]),
    "twelve random coherent states": ([tuple(rng.uniform(-1, 1, 2)) for _ in range(12)], list(rng.random(12))),
    "lattice of 9 states near the maximum q=0": ([(0.25 * i, 0.25 * j) for i in (-1, 0, 1) for j in (-1, 0, 1)], [1.0] * 9),
    # where the third derivative sin q is largest, with structure along p (large W~_pp): E_Moy is of order sigma
    "two states at q=pi/2, p=+-0.15": ([(pi / 2, 0.15), (pi / 2, -0.15)], [0.5, 0.5]),
    "two states at q=pi/2, p=0 and 0.3": ([(pi / 2, 0.0), (pi / 2, 0.3)], [0.7, 0.3]),
}
rows = []
for hbar in (0.2, 0.1, 0.05):
    for eta in (1.0, 0.7, 0.4):
        for lab, (c, w) in configs.items():
            w = list(np.asarray(w) / np.sum(w))
            sig = sqrt(hbar / (2 * eta))
            # step dividing hbar/2 and about sigma/10
            n = max(1, int(round((hbar / 2) / (sig / 10))))
            r = run(c, w, hbar, eta, lab, hstep=(hbar / 2) / n)
            rows.append(r)
            print(hbar, eta, lab[:18], "J %.4f | N_Q %.7f %.7f | N_cl %.7f | E_Moy %.2e | rem %.2e <= %.2e (%.3f) | drop E_Moy: %.2f"
                  % (r["J"], r["N_Q_two_point"], r["N_Q_schroedinger"], r["N_cl"], r["E_Moy"], r["remainder"], r["bound"],
                     r["ratio_rem_to_bound"], r["power_check |N_Q - N_cl| / bound"]), flush=True)
json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else "out/coherent_mixtures.json", "w"), indent=1)
