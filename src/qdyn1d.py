"""Exact instantaneous coarse-grained entropy production for one mode, from the
Schroedinger equation (independent of the Moyal expansion).

N = int s . (J_Q * gamma) dy = - dS/dt = int (d rho/dt) ln rho,
with d|<z|psi>|^2/dt = (2/hbar) Im( conj(<z|psi>) <z|H psi> ).
"""
import numpy as np
from math import pi


class PhaseGrid:
    def __init__(self, hbar, nx=640, dx=0.02, pmax=5.0):
        self.hbar = hbar
        self.nx, self.dx = nx, dx
        self.x = (np.arange(nx) - nx // 2) * dx
        pf = 2 * pi * hbar * np.fft.fftfreq(nx, d=dx)      # momenta of the FFT
        order = np.argsort(pf)
        self.order = order[np.abs(pf[order]) <= pmax]
        self.p = pf[self.order]
        self.dp = self.p[1] - self.p[0]
        self.q = self.x.copy()
        self.Qg, self.Pg = np.meshgrid(self.q, self.p, indexing="ij")
        kq = 2 * pi * np.fft.fftfreq(len(self.q), d=dx)
        kp = 2 * pi * np.fft.fftfreq(len(self.p), d=self.dp)
        self.KQ, self.KP = np.meshgrid(kq, kp, indexing="ij")
        self.kx = 2 * pi * np.fft.fftfreq(nx, d=dx)

    def amp(self, phi):
        """<z|phi> on the (q, p) grid, up to a (q,p)-dependent phase common to all phi."""
        h = self.hbar
        out = np.empty((len(self.q), len(self.p)), complex)
        for i, q in enumerate(self.q):
            f = np.exp(-(self.x - q) ** 2 / (2 * h)) * phi
            F = np.fft.fft(f) * self.dx          # sum f(x) exp(-i k x) dx, k = p/hbar
            out[i] = F[self.order]
        return out * (pi * h) ** (-0.25)

    def H(self, psi, V):
        h = self.hbar
        kin = np.fft.ifft((h * self.kx) ** 2 / 2 * np.fft.fft(psi))
        return kin + V(self.x) * psi

    def smooth(self, f, t):
        if t <= 0:
            return f
        F = np.fft.fft2(f) * np.exp(-t * (self.KQ ** 2 + self.KP ** 2) / 2)
        return np.real(np.fft.ifft2(F))

    def d(self, f, axis):
        K = self.KQ if axis == 0 else self.KP
        return np.real(np.fft.ifft2(1j * K * np.fft.fft2(f)))

    def area(self):
        return self.dx * self.dp


def husimi_and_rate(G, psis, weights, V):
    """Q and dQ/dt for the mixture sum_i w_i |psi_i><psi_i| (psi normalised on the x grid)."""
    h = G.hbar
    Q = 0; dQ = 0
    for psi, w in zip(psis, weights):
        psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2) * G.dx)
        A = G.amp(psi); B = G.amp(G.H(psi, V))
        Q = Q + w * np.abs(A) ** 2 / (2 * pi * h)
        dQ = dQ + w * (2 / h) * np.imag(np.conj(A) * B) / (2 * pi * h)
    return Q, dQ


def production(G, Q, dQ, eta):
    """returns dict with N (exact), J, sigma2 and the score fields at resolution eta."""
    h = G.hbar
    s2 = h / (2 * eta)
    rho = G.smooth(Q, s2 - h / 2); drho = G.smooth(dQ, s2 - h / 2)
    norm = rho.sum() * G.area()
    rho = rho / norm; drho = drho / norm
    m = rho > 1e-13 * rho.max()
    lr = np.where(m, np.log(np.where(m, rho, 1)), 0)
    N = np.sum(np.where(m, drho * lr, 0)) * G.area()
    rq, rp = G.d(rho, 0), G.d(rho, 1)
    sq = np.where(m, rq / np.where(m, rho, 1), 0); sp = np.where(m, rp / np.where(m, rho, 1), 0)
    J = s2 * np.sum(rho * (sq ** 2 + sp ** 2)) * G.area()
    return dict(N=N, J=J, s2=s2, rho=rho, sq=sq, sp=sp, mask=m, rq=rq, rp=rp)
