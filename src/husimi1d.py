"""One-mode phase-space tools: Husimi functions from the Bargmann amplitude,
Gaussian coarse-graining by FFT, and the dimensionless Fisher information.

Conventions (hbar is a parameter):
  z = (q + i p)/sqrt(2 hbar),   <z|alpha> = exp(-|z|^2/2 - |alpha|^2/2 + conj(z) alpha),
  <z|n> = exp(-|z|^2/2) conj(z)^n / sqrt(n!),   Q = |<z|psi>|^2 / (2 pi hbar).
  rho_coarse = W * gamma_{sigma^2} = Q * gamma_{sigma^2 - hbar/2},  eta = hbar/(2 sigma^2).
  J = sigma^2 * int |grad rho|^2 / rho   (one mode, two phase-space directions).
"""
import numpy as np
from math import factorial, sqrt, pi


class Grid:
    def __init__(self, n=1201, h=0.015):
        self.n, self.h = n, h
        self.x = (np.arange(n) - (n - 1) / 2) * h
        self.Q, self.P = np.meshgrid(self.x, self.x, indexing="ij")
        k = 2 * np.pi * np.fft.fftfreq(n, d=h)
        self.KQ, self.KP = np.meshgrid(k, k, indexing="ij")

    def zc(self, hbar):
        return (self.Q + 1j * self.P) / np.sqrt(2 * hbar)


def amp_coherent(g, hbar, q0, p0):
    z = g.zc(hbar)
    a = (q0 + 1j * p0) / sqrt(2 * hbar)
    return np.exp(-np.abs(z) ** 2 / 2 - abs(a) ** 2 / 2 + np.conj(z) * a)


def amp_fock(g, hbar, n):
    z = g.zc(hbar)
    return np.exp(-np.abs(z) ** 2 / 2) * np.conj(z) ** n / sqrt(factorial(n))


def amp_fock_sum(g, hbar, coeffs):
    """sum_n c_n <z|n>, stable recursion for moderate n."""
    z = g.zc(hbar)
    zb = np.conj(z)
    base = np.exp(-np.abs(z) ** 2 / 2)
    out = np.zeros_like(z)
    term = base.astype(complex)
    for n, c in enumerate(coeffs):
        if n > 0:
            term = term * zb / sqrt(n)
        if c != 0:
            out = out + c * term
    return out


def husimi_from_amp(g, hbar, amp):
    Q = np.abs(amp) ** 2 / (2 * pi * hbar)
    return Q / (Q.sum() * g.h ** 2)  # normalise numerically (non-orthogonal superpositions)


def smooth(g, f, t):
    """convolve with the centred isotropic Gaussian of variance t (t >= 0)."""
    if t <= 0:
        return f
    F = np.fft.fft2(f) * np.exp(-t * (g.KQ ** 2 + g.KP ** 2) / 2)
    return np.real(np.fft.ifft2(F))


def grad(g, f):
    F = np.fft.fft2(f)
    return np.real(np.fft.ifft2(1j * g.KQ * F)), np.real(np.fft.ifft2(1j * g.KP * F))


def fisher_J(g, rho, sigma2, components=False):
    gq, gp = grad(g, rho)
    m = rho > 1e-14 * rho.max()   # below this, FFT round-off dominates |grad rho|^2/rho
    dens_q = np.where(m, gq ** 2 / np.where(m, rho, 1), 0.0)
    dens_p = np.where(m, gp ** 2 / np.where(m, rho, 1), 0.0)
    Jq = sigma2 * dens_q.sum() * g.h ** 2
    Jp = sigma2 * dens_p.sum() * g.h ** 2
    if components:
        return Jq + Jp, Jq, Jp
    return Jq + Jp


def coarse(g, hbar, eta, Q):
    """rho at resolution sigma^2 = hbar/(2 eta) from the Husimi function Q."""
    sigma2 = hbar / (2 * eta)
    return smooth(g, Q, sigma2 - hbar / 2), sigma2


def J_of_Q(g, hbar, eta, Q):
    rho, s2 = coarse(g, hbar, eta, Q)
    rho = np.maximum(rho, 0.0)
    return fisher_J(g, rho, s2)


def J_gauss_squeezed(eta, r):
    """exact per-mode J of a squeezed Gaussian pure state at eta."""
    return 1 / (1 + eta * np.exp(2 * r)) + 1 / (1 + eta * np.exp(-2 * r))
