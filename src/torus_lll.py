"""Periodic (torus) pure states: the limit of pure states spread over a large region.

A pure state on the phase-space torus R^2/Lambda with N flux quanta (cell area 2 pi hbar N)
is a vector c in C^N.  Its Wigner function is periodic with Fourier coefficients
    W_K = chi(K)/A,   chi(m b1 + n b2) = exp(i pi m n / N) <c| X^m Z^n |c>,
(X shift, Z clock, X Z = w^{-1} Z X, w = exp(2 pi i/N)), and the coarse-grained density
at resolution sigma has coefficients W_K exp(-sigma^2 |K|^2 / 2).
J = sigma^2 <|grad rho|^2/rho>_cell / <rho>_cell.
Validation built in: at eta = 1 every c must give J = 1 (Carlen's identity) and rho >= 0.
"""
import numpy as np


def lattice(tau, N, hbar=1.0):
    A = 2 * np.pi * hbar * N
    s = np.sqrt(A / tau.imag)
    L = np.array([[s, s * tau.real], [0.0, s * tau.imag]])   # columns L1, L2
    B = 2 * np.pi * np.linalg.inv(L).T                        # columns b1, b2
    return L, B, A


def chi_table(c, M):
    """chi(m,n) for |m|,|n| <= M."""
    N = len(c)
    c = c / np.linalg.norm(c)
    w = np.exp(2j * np.pi / N)
    j = np.arange(N)
    out = np.zeros((2 * M + 1, 2 * M + 1), complex)
    for m in range(-M, M + 1):
        Xc = np.roll(c, -m)                    # X^{-m} c  (X|j> = |j+1>)
        for n in range(-M, M + 1):
            # <c| X^m Z^n |c> = < X^{-m} c | Z^n c >
            val = np.vdot(Xc, (w ** (n * j)) * c)
            out[m + M, n + M] = np.exp(1j * np.pi * m * n / N) * val
    return out


def J_torus(c, tau, eta, hbar=1.0, M=14, G=96, return_rho=False):
    N = len(c)
    L, B, A = lattice(tau, N, hbar)
    sigma2 = hbar / (2 * eta)
    chi = chi_table(np.asarray(c, complex), M)
    m = np.arange(-M, M + 1)
    MM, NN = np.meshgrid(m, m, indexing="ij")
    Kq = MM * B[0, 0] + NN * B[0, 1]
    Kp = MM * B[1, 0] + NN * B[1, 1]
    coef = chi / A * np.exp(-sigma2 * (Kq ** 2 + Kp ** 2) / 2)
    coef = coef * np.exp(2j * np.pi * (MM + NN) * 0.37 / G)   # off-lattice sampling grid
    # evaluate on fractional grid u,v in [0,1): exp(i K.x) = exp(2 pi i (m u + n v))
    def synth(cf):
        F = np.zeros((G, G), complex)
        F[MM % G, NN % G] += cf
        return np.fft.ifft2(F) * G * G
    rho = synth(coef).real
    gq = synth(1j * Kq * coef).real
    gp = synth(1j * Kp * coef).real
    ok = rho > 1e-12 * np.mean(rho)          # exact zeros of Q (eta = 1) have measure zero
    J = sigma2 * np.sum(np.where(ok, (gq ** 2 + gp ** 2) / np.where(ok, rho, 1), 0)) / rho.size / np.mean(rho)
    if return_rho:
        return J, rho
    return J
