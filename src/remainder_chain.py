"""Theorem R for mixed states: numerical check of every step, one mode,
V(q) = cos q (m_3 = 1), eta = 1.  rho = sum_j p_j |psi_j><psi_j| (any ensemble).
Vector amplitude v_j = sqrt(p_j) A_j;  Q = ||v||^2/(2 pi hbar),  beta = <v(z), v(z - eta)>.
Checked:
  N from the two-point formula = N from ln Q directly = N from the Schroedinger equation (qdyn1d);
  step 1: int |sqrt(xy) ln(x/y) - (x-y)|          <= (8/27) c_A sigma^3 E_Q|s~_p|^3;
  step 2: int ||f - f_eta||^3 <= sigma^3 Mbar_3,   int |x-y|(1-cos psi) <= c_B int ||f-f_eta||^3;
  step 3: int |S - S_0|  <= refined bound (notes, Sec. C3) with Mbar_3 = sum p_j E_j|s~_j|^3;
  total: |N - Gamma_lin| <= C_R sigma.
Writes out/remainder_chain.json."""
import json, sys
import numpy as np
from math import pi, sqrt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import qdyn1d as D

const = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "out/constants_rigorous.json"))
F1 = const["final"]["d=1"]
theta = F1["theta_refined"]
cst = const["interval_bounds"][str(theta)]
cA, cB, e3, Lg2, cg = 9 / 8, 2.0, 2 * sqrt(2 / pi), 2.0, 2.0
import os
cC, Lp = cst["c_C_upper"], cst["L'_vec_upper"]
# C_R of Theorem R (d = 1), rounded up: out/constants_safe.json next to the constants file
CR = json.load(open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else "out/constants_rigorous.json")), "constants_safe.json")))["d"]["1"]["C_R_disp"]


def amps(x, dx, psi, q, sel, p, hbar):
    psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2) * dx)
    a = np.empty((len(q), len(p)), complex); X1 = np.empty_like(a)
    norm = (pi * hbar) ** (-0.25)
    for i, q0 in enumerate(q):
        gg = np.exp(-(x - q0) ** 2 / (2 * hbar)) * psi
        ph = np.exp(1j * p * q0 / hbar)
        a[i] = np.fft.fft(gg)[sel] * dx * norm * ph
        X1[i] = np.fft.fft((x - q0) * gg)[sel] * dx * norm * ph
    return a, X1


def run(hbar, m, nx, funs, weights, label, qmax=3.2, pmax=3.2, stride=2):
    sig = sqrt(hbar / 2)
    Lx = 2 * pi * m; dx = Lx / nx
    x = (np.arange(nx) - nx // 2) * dx
    kx = 2 * pi * np.fft.fftfreq(nx, d=dx)
    pf = hbar * kx; order = np.argsort(pf); dp = hbar / m
    sel = order[np.abs(pf[order]) <= pmax + 1e-12]
    p = pf[sel]
    qi = np.arange(0, nx, stride); qi = qi[np.abs(x[qi]) <= qmax]
    q = x[qi]; dq = stride * dx
    w = np.asarray(weights, float); w = w / w.sum()
    comps = [amps(x, dx, f(x), q, sel, p, hbar) for f in funs]
    v = np.stack([np.sqrt(wj) * c[0] for wj, c in zip(w, comps)])        # (n, q, p)
    X = np.stack([np.sqrt(wj) * c[1] for wj, c in zip(w, comps)])
    sh = m
    b = np.zeros_like(v); b[:, :, sh:] = v[:, :, :-sh]                    # v(q, p - hbar)
    bp = np.zeros_like(v); bp[:, :, :-sh] = v[:, :, sh:]
    A2 = np.sum(np.abs(v) ** 2, 0); B2 = np.sum(np.abs(b) ** 2, 0)
    dz = dq * dp; unit = (2 * pi * hbar) * sig ** 3
    ok = A2 > 1e-26 * A2.max(); okb = ok & (B2 > 1e-26 * A2.max())
    Qg = np.broadcast_to(q[:, None], A2.shape)
    E = lambda f: float(np.sum(f * A2) * dz / (2 * pi * hbar))
    # mixture score t = sum conj(v_j) X_j / (sigma ||v||^2);  component-rms |tau|_*^2 = sum |X_j|^2/(sigma^2 ||v||^2)
    t = np.where(ok, np.sum(np.conj(v) * X, 0) / (sig * np.where(ok, A2, 1)), 0)
    tstar2 = np.where(ok, np.sum(np.abs(X) ** 2, 0) / (sig ** 2 * np.where(ok, A2, 1)), 0)
    J = E(np.abs(t) ** 2); M3 = E(np.abs(t) ** 3)
    Mbar = 0.0
    for wj, c in zip(w, comps):
        a_, X_ = c
        aa2 = np.abs(a_) ** 2; okj = aa2 > 1e-26 * aa2.max()
        tj = np.where(okj, X_ / (sig * np.where(okj, a_, 1)), 0)
        Mbar += wj * float(np.sum(aa2 * np.abs(tj) ** 3) * dz / (2 * pi * hbar))
    Nkin = E(t.real * t.imag)
    Gam = Nkin + E(np.cos(Qg) * t.real * t.imag)
    beta = np.sum(np.conj(v) * b, 0)
    Dd = np.where(okb, np.log(np.where(okb, A2 / np.maximum(B2, 1e-300), 1)), 0)
    NV_sym = (1 / hbar) * np.sum(Dd * np.imag(np.exp(1j * Qg) * beta)) * dz / (2 * pi * hbar)
    lnQ = np.where(ok, np.log(np.where(ok, A2, 1)), 0)
    BV = np.sum(np.conj(v) * 0.5 * (np.exp(1j * Qg) * b + np.exp(-1j * Qg) * bp), 0)
    NV_direct = (2 / hbar) * np.sum(lnQ * np.imag(BV)) * dz / (2 * pi * hbar)
    G = D.PhaseGrid(hbar, nx=nx, dx=dx, pmax=pmax)
    Qd, dQd = D.husimi_and_rate(G, [f(G.x) for f in funs], list(w), lambda xx: np.cos(xx))
    N_schr = D.production(G, Qd, dQd, 1.0)["N"]
    xA, yB = A2, B2
    s1 = np.sum(np.where(okb, np.abs(np.sqrt(xA * yB) * Dd - (xA - yB)), 0)) * dz / unit
    s1_bound = (8 / 27) * cA * E(np.abs(t.imag) ** 3)
    nv = np.sqrt(A2); nb = np.sqrt(B2)
    f = np.where(nv > 0, v * np.maximum(nv, 1e-300) ** (-1 / 3), 0)
    fb = np.where(nb > 0, b * np.maximum(nb, 1e-300) ** (-1 / 3), 0)
    df3 = np.sum(np.sum(np.abs(f - fb) ** 2, 0) ** 1.5) * dz / unit
    cospsi = np.where(okb, np.real(beta) / np.maximum(nv * nb, 1e-300), 1)
    s2 = np.sum(np.abs(xA - yB) * (1 - cospsi)) * dz / unit
    S = np.where(okb, (xA - yB) * np.imag(beta) / np.maximum(nv * nb, 1e-300), 0)
    S0 = sig ** 2 * np.imag(t ** 2) * A2
    s3 = np.sum(np.abs(S - S0)) * dz / unit
    R2 = b - v - 1j * X
    R2n2 = np.sum(np.abs(R2) ** 2, 0)
    good = sig * np.sqrt(tstar2) <= theta
    T3star = E(tstar2 ** 1.5)                        # <= Mbar
    s3_bound = (max(cC, 2 / theta ** 2 + 2 / theta) * T3star
                + Lp * np.sum(sig * np.sqrt(tstar2) * nv * np.sqrt(R2n2)) * dz / unit
                + (0.5 * Lg2 + cg / (1 - theta) ** 2) * np.sum(np.where(good, R2n2, 0)) * dz / unit
                + 2 * np.sqrt(np.sum(np.where(good, 0, A2)) * dz / unit * np.sum(R2n2) * dz / unit)
                + 2 * np.sum(sig * np.sqrt(tstar2) * nv * np.sqrt(R2n2)) * dz / unit
                + np.sum(np.where(good, 0, R2n2)) * dz / unit)
    rem = NV_sym + Nkin - Gam
    return {"label": label, "hbar": hbar, "weights": list(w), "J": J, "M3_mixture": M3, "Mbar3": Mbar,
            "N_two_point": float(NV_sym + Nkin), "N_direct": float(NV_direct + Nkin), "N_schroedinger": float(N_schr),
            "Gamma_lin": Gam, "rem_over_sigma": float(rem / sig), "C_R": CR,
            "step1": [float(s1), s1_bound], "step2_df3_vs_Mbar": [float(df3), Mbar],
            "step2": [float(s2), cB * float(df3)], "step3": [float(s3), float(s3_bound)]}


def gauss(a_, q0, p0, hbar, poly=None):
    def f(x):
        v = np.exp(-a_ * (x - q0) ** 2 / (2 * hbar) + 1j * p0 * (x - q0) / hbar)
        return v if poly is None else poly(x) * v
    return f


rows = []
for hbar, m, nx in ((0.2, 16, 8192), (0.1, 16, 8192), (0.05, 16, 16384)):
    sg = sqrt(hbar / 2)
    mixes = [
        ("two coherent states", [gauss(1.0, 0.3, 0, hbar), gauss(1.0, -0.4, 0.2, hbar)], [0.5, 0.5]),
        ("squeezed + one-zero state", [gauss(0.3 + 0.6j, 0, 0, hbar), gauss(0.6 + 0.3j, 0.1, 0.2, hbar, lambda x: (x - 0.1 + 0.3j * sg))], [0.7, 0.3]),
        ("three squeezed states", [gauss(0.12 + 0.85j, 0, 0, hbar), gauss(0.3 + 0.6j, 0.5, 0.2, hbar), gauss(0.25 + 0.7j, -0.3, -0.1, hbar)], [0.4, 0.4, 0.2]),
        ("cat + its dephased halves", [lambda x, h=hbar, s=sg: gauss(1.0, 2.5 * s, 0, h)(x) + gauss(1.0, -2.5 * s, 0.3 * s, h)(x),
                                       gauss(1.0, 2.5 * sg, 0, hbar), gauss(1.0, -2.5 * sg, 0.3 * sg, hbar)], [0.5, 0.25, 0.25]),
        ("three-zero state + 1e-3 coherent", [gauss(1.0, 0.0, 0.0, hbar, lambda x: (x / sg) ** 3 - 3 * (x / sg) / 2 + 0.4j), gauss(1.0, 0.2, 0, hbar)], [0.999, 0.001]),
        ("squeezed one-zero + squeezed", [gauss(0.25 + 0.7j, 0.0, 0.0, hbar, lambda x: (x - 0.2j * sg)), gauss(0.12 + 0.85j, 0.1, 0, hbar)], [0.5, 0.5]),
    ]
    for lab, funs, w in mixes:
        r = run(hbar, m, nx, funs, w, lab)
        rows.append(r)
        print(hbar, lab[:14], "J %.4f M3 %.3f Mbar %.3f | N %.6f %.6f %.6f | rem/sig %.4f | s1 %.3f<=%.3f  df3 %.3f<=%.3f  s2 %.3f<=%.3f  s3 %.3f<=%.2f"
              % (r["J"], r["M3_mixture"], r["Mbar3"], r["N_two_point"], r["N_direct"], r["N_schroedinger"], r["rem_over_sigma"],
                 *r["step1"], *r["step2_df3_vs_Mbar"], *r["step2"], *r["step3"]), flush=True)
json.dump(rows, open(sys.argv[1] if len(sys.argv) > 1 else "out/remainder_chain.json", "w"), indent=1)
