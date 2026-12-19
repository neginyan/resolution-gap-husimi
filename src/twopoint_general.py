"""general states below the cut (eta < 1), one mode, V = cos(k q).
(1) The Husimi-based two-point formula
        N_V = (1/hbar) int ln( rho(z) / rho(z - eta_k) ) Im[ B_k(z) ] dz,
        B_k = (e^{ikq} beta_k) * gamma_{sigt^2},  beta_k(z) = conj(A(z)) A(z - eta_k) / (2 pi hbar),
    against the Schroedinger equation (qdyn1d), and the per-frequency bound |N_V| <= |k| sqrt(J)/sigma.
(2) The expansion  N = Gamma_lin + E2 + EMoy + remainder  at resolution sigma,
        E2   = -(sigma/2)  E[ s~_p V'''(Y_q) W~_qq ],   EMoy = (eta^2 sigma/6) E[ V'''(Y_q) s~_p W~_pp ],
    and the scaling of the remainder with sigma (power check: drop E2 or EMoy).
Writes out/twopoint_general.json."""
import json, sys
import numpy as np
from math import pi, sqrt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import qdyn1d as D


def gauss(a_, q0, p0, hbar, poly=None):
    def f(x):
        v = np.exp(-a_ * (x - q0) ** 2 / (2 * hbar) + 1j * p0 * (x - q0) / hbar)
        return v if poly is None else poly(x) * v
    return f


def two_point(hbar, eta, k, psi_fun, m=16, nx=8192, qmax=3.6, pmax=3.6, stride=2):
    sig2 = hbar / (2 * eta); st2 = sig2 - hbar / 2
    Lx = 2 * pi * m; dx = Lx / nx
    x = (np.arange(nx) - nx // 2) * dx
    kx = 2 * pi * np.fft.fftfreq(nx, d=dx)
    pf = hbar * kx; order = np.argsort(pf); dp = hbar / m
    sel = order[np.abs(pf[order]) <= pmax + 1e-12]; p = pf[sel]
    qi = np.arange(0, nx, stride); qi = qi[np.abs(x[qi]) <= qmax]; q = x[qi]; dq = stride * dx
    psi = psi_fun(x); psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2) * dx)
    a = np.empty((len(q), len(p)), complex)
    norm = (pi * hbar) ** (-0.25)
    for i, q0 in enumerate(q):
        a[i] = np.fft.fft(np.exp(-(x - q0) ** 2 / (2 * hbar)) * psi)[sel] * dx * norm * np.exp(1j * p * q0 / hbar)
    sh = m * k
    b = np.zeros_like(a); b[:, sh:] = a[:, :-sh]
    Q = np.abs(a) ** 2 / (2 * pi * hbar)
    beta = np.conj(a) * b / (2 * pi * hbar)
    Qg = q[:, None] * np.ones_like(p)[None, :]
    KQ, KP = np.meshgrid(2 * pi * np.fft.fftfreq(len(q), d=dq), 2 * pi * np.fft.fftfreq(len(p), d=dp), indexing="ij")
    ker = np.exp(-st2 * (KQ ** 2 + KP ** 2) / 2)
    sm = lambda f: np.fft.ifft2(np.fft.fft2(f) * ker)
    rho = np.real(sm(Q)); B = sm(np.exp(1j * k * Qg) * beta)
    rho_sh = np.zeros_like(rho); rho_sh[:, sh:] = rho[:, :-sh]
    ok = (rho > 1e-14 * rho.max()) & (rho_sh > 1e-14 * rho.max())
    dz = dq * dp
    NV = (1 / hbar) * np.sum(np.where(ok, np.log(np.where(ok, rho / np.where(ok, rho_sh, 1), 1)) * np.imag(B), 0)) * dz
    L1 = (1 / hbar) * np.sum(np.abs(rho - rho_sh)) * dz
    rp = np.real(np.fft.ifft2(1j * KP * np.fft.fft2(rho))); rq = np.real(np.fft.ifft2(1j * KQ * np.fft.fft2(rho)))
    m_ = rho > 1e-12 * rho.max()
    J = sig2 * np.sum(np.where(m_, (rq ** 2 + rp ** 2) / np.where(m_, rho, 1), 0)) * dz
    return float(NV), float(L1), float(J)


def schroedinger(hbar, eta, k, psi_fun):
    G = D.PhaseGrid(hbar, nx=1024 if hbar < 0.08 else 768, dx=0.0125 if hbar < 0.08 else 0.016, pmax=4.5)
    psi = psi_fun(G.x)
    QV, dQV = D.husimi_and_rate(G, [psi], [1.0], lambda xx: np.cos(k * xx))
    Q0, dQ0 = D.husimi_and_rate(G, [psi], [1.0], lambda xx: 0 * xx)
    rV = D.production(G, QV, dQV, eta); r0 = D.production(G, Q0, dQ0, eta)
    rho, sq, sp, s2 = rV["rho"], rV["sq"], rV["sp"], rV["s2"]
    A = G.area(); sig = sqrt(s2)
    Wqq = s2 * G.d(G.d(rho, 0), 0) / np.where(rV["mask"], rho, 1)
    Wpp = s2 * G.d(G.d(rho, 1), 1) / np.where(rV["mask"], rho, 1)
    E = lambda f: float(np.sum(np.where(rV["mask"], rho * f, 0)) * A)
    V3 = k ** 3 * np.sin(k * G.Qg)
    Gam = E(s2 * sq * sp * (1 + k ** 2 * np.cos(k * G.Qg)))
    E2 = -(sig / 2) * E(sig * sp * V3 * Wqq)
    EM = (eta ** 2 * sig / 6) * E(sig * sp * V3 * Wpp)
    return {"N": rV["N"], "N_V": rV["N"] - r0["N"], "J": rV["J"], "Gamma_lin": Gam, "E2": E2, "EMoy": EM, "sigma": sig}


states = {
    "Fock 1": lambda h: gauss(1.0, 0.0, 0.0, h, lambda x: x),
    "Fock 2": lambda h: gauss(1.0, 0.0, 0.0, h, lambda x: 2 * x ** 2 / h - 1),
    "cat": lambda h: (lambda x, h=h: gauss(1.0, 2.5 * sqrt(h / 2), 0, h)(x) + gauss(1.0, -2.5 * sqrt(h / 2), 0.3 * sqrt(h / 2), h)(x)),
    "squeezed at q=0.3": lambda h: gauss(0.3 + 0.6j, 0.3, 0.1, h),
}
rows = []
for hbar in (0.2, 0.1, 0.05):
    for eta in (0.7, 0.5, 0.3):
        for k in (1, 3):
            for name, sf in states.items():
                f = sf(hbar)
                NV2, L1, J2 = two_point(hbar, eta, k, f)
                s = schroedinger(hbar, eta, k, f)
                sig = s["sigma"]
                rem = s["N"] - s["Gamma_lin"] - s["E2"] - s["EMoy"]
                unit = sig ** 2 * sqrt(s["J"])
                r = {"hbar": hbar, "eta": eta, "k": k, "state": name, "N_V two-point": NV2, "N_V Schroedinger": s["N_V"],
                     "|N_V|": abs(NV2), "L1 bound (1/hbar) int|rho - rho_eta|": L1, "|k| sqrt(J)/sigma": k * sqrt(s["J"]) / sig,
                     "remainder/(sigma^2 sqrtJ)": rem / unit, "without E2": (rem + s["E2"]) / unit,
                     "without EMoy": (rem + s["EMoy"]) / unit, "J": s["J"]}
                rows.append(r)
                print(hbar, eta, k, name[:9], "NV %.6f %.6f | L1 %.4f <= %.3f | rem %.3f, noE2 %.2f, noEM %.2f"
                      % (NV2, s["N_V"], L1, r["|k| sqrt(J)/sigma"], r["remainder/(sigma^2 sqrtJ)"], r["without E2"], r["without EMoy"]), flush=True)
json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else "out/twopoint_general.json", "w"), indent=1)
