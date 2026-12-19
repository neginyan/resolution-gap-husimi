"""try to break "E_Q|s~|^3 is uniformly bounded over pure states at eta = 1".
The search plan was written before computing.  hbar = 1, sigma^2 = 1/2.
Writes out/third_moment_search.json.
"""
import json, sys, time
import numpy as np
from math import sqrt, pi, lgamma, factorial
from scipy.integrate import quad
from scipy.optimize import minimize
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import husimi1d as H
import torus_lll as T

hbar = 1.0; s2 = 0.5
rng = np.random.default_rng(2025)
res = {}
t0 = time.time()


class SGrid(H.Grid):
    """grid shifted off the symmetry axes, so that zeros of Q do not sit on grid points."""
    def __init__(self, n, h, off=(0.37, 0.21)):
        super().__init__(n, h)
        self.Q = self.Q + off[0] * h; self.P = self.P + off[1] * h


def M_grid(g, Q, power=3, eps_rel=0.0):
    """sigma^p int |grad Q|^p / (Q + eps)^(p-1).  eps > 0 gives a lower bound of the moment whose
    integrand is bounded at the zeros (used inside optimisers, which otherwise push a zero onto a
    grid point and exploit the 1/|w| singularity of the quadrature)."""
    gq, gp = H.grad(g, Q)
    if eps_rel > 0:
        return float(s2 ** (power / 2) * np.sum(np.sqrt(gq ** 2 + gp ** 2) ** power / (Q + eps_rel * Q.max()) ** (power - 1)) * g.h ** 2)
    m = Q > 1e-9 * Q.max()      # below this the FFT derivative is round-off; the excluded mass is negligible
    a = np.where(m, np.sqrt(gq ** 2 + gp ** 2) / np.where(m, Q, 1), 0)
    return float(s2 ** (power / 2) * np.sum(Q * a ** power) * g.h ** 2)


def bargmann(g, coeffs):
    """amplitude for F(zeta) = sum_n coeffs[n] zeta^n (not Fock-normalised), zeta = conj z."""
    z = g.zc(hbar); zb = np.conj(z)
    out = np.zeros_like(z); p = np.ones_like(z)
    for c in coeffs:
        out = out + c * p; p = p * zb
    return np.exp(-np.abs(z) ** 2 / 2) * out


def Qof(g, amp):
    return H.husimi_from_amp(g, hbar, amp)


# 1. Fock states: exact radial integral
def fock_M(n, power=3):
    if n == 0:
        f = lambda r: r ** power * np.exp(-r * r) * 2 * r
        return quad(f, 0, np.inf)[0]
    lg = lgamma(n + 1)
    f = lambda r: abs(r - n / r) ** power * np.exp(2 * n * np.log(r) - r * r - lg) * 2 * r
    c = sqrt(n)
    return quad(f, 0, c, limit=400)[0] + quad(f, c, c + 12, limit=400)[0]
res["fock"] = {str(n): fock_M(n) for n in (0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 400)}
res["fock"]["limit 2*sqrt(2/pi)"] = 2 * sqrt(2 / pi)

g = SGrid(1201, 0.02)
coh = lambda q0, p0: H.amp_coherent(g, hbar, q0, p0)

# 2. cats, from exact amplitudes (no numerical derivative: between two distant packets Q is
#    ~1e-13 of its maximum and an FFT derivative there is round-off).  The family
#    zeta^n x squeezed vacuum needs a wider grid and is in third_moment_lattice.py.
def cat_M3(alpha, c):
    zeta = (g.Q - 1j * g.P) / sqrt(2)
    e1 = np.exp(alpha * zeta - alpha ** 2 / 2); e2 = np.exp(-alpha * zeta - alpha ** 2 / 2)
    F = e1 + c * e2; Fp = alpha * (e1 - c * e2)
    w = np.abs(F) ** 2 * np.exp(-np.abs(zeta) ** 2)
    m = w > 1e-300
    t = np.where(m, Fp / np.where(m, F, 1) - np.conj(zeta), 0)
    return float(np.sum(w * np.abs(t) ** 3) / np.sum(w)), float(np.sum(w * np.abs(t) ** 2) / np.sum(w))
fam = {}
for a in (1.0, 2.0, 3.0, 4.0, 5.0):
    for nm, c in (("even", 1), ("odd", -1), ("i", 1j), ("0.2", 0.2), ("5i", 5j)):
        v, J = cat_M3(a, c)
        fam[f"cat alpha={a} c={nm}"] = {"M3": v, "J_check": J}
res["cats_exact_amplitudes"] = fam

# 3. high-order and clustered zeros
fam = {}
z = g.zc(hbar); zb = np.conj(z); env = np.exp(-np.abs(z) ** 2 / 2)
for m in (1, 2, 3, 4, 6):
    for a in (0.3, 1.0, 2.0, 3.0):
        fam[f"(z-a)^{m}(z+a)^{m}, a={a}"] = M_grid(g, Qof(g, env * (zb - a) ** m * (zb + a) ** m))
for m in (2, 3, 5, 8, 12):
    for rho in (0.5, 1.0, 2.0, 3.0, 5.0):
        fam[f"z^{m}-rho^{m}, rho={rho}"] = M_grid(g, Qof(g, env * (zb ** m - rho ** m)))
res["high_order_and_ring_zeros"] = fam

# 4. zeros placed where the mass is small
fam = {}
for m in (3, 6, 12):
    for eps in (1e-1, 1e-3, 1e-6):
        fam[f"1+eps z^{m}, eps={eps}"] = M_grid(g, Qof(g, env * (1 + eps * zb ** m / sqrt(factorial(m)))))
for c in (1.0, 2.0, 4.0):
    for eps in (1e-1, 1e-3, 1e-6):
        fam[f"1+eps exp(c z), c={c}, eps={eps}"] = M_grid(g, Qof(g, env * (1 + eps * np.exp(c * zb - c * c / 2))))
res["zeros_in_small_mass_regions"] = fam

# 5. maximise over polynomial coefficients (degree <= 16)
gs = SGrid(301, 0.07)
def negM(x, nmax=17):
    c = x[:nmax] + 1j * x[nmax:]
    return -M_grid(gs, H.husimi_from_amp(gs, hbar, H.amp_fock_sum(gs, hbar, c)), eps_rel=1e-3)
best = (0, None)
for s in range(4):
    r = minimize(negM, rng.normal(size=34), method="L-BFGS-B", options={"maxiter": 60})
    if -r.fun > best[0]:
        best = (-r.fun, r.x)
c = best[1][:17] + 1j * best[1][17:]
fine = {}
for off in ((0.37, 0.21), (0.11, 0.43), (0.29, 0.07)):
    gf = SGrid(1201, 0.0175, off)
    fine[str(off)] = M_grid(gf, H.husimi_from_amp(gf, hbar, H.amp_fock_sum(gf, hbar, c)))
res["polynomial_optimiser_deg16"] = {"max_regularised_objective": best[0], "raw_on_three_shifted_fine_grids": fine,
    "Fock_weights": [round(float(abs(v) ** 2 / np.sum(np.abs(c) ** 2)), 4) for v in c]}
print("poly opt", res["polynomial_optimiser_deg16"], time.time() - t0, flush=True)

# 6a. random-phase superpositions
gw = SGrid(1601, 0.03)
fam = {}
for K, R in ((10, 4), (40, 6), (120, 8), (300, 12)):
    vals = []
    for s in range(3):
        r_ = R * np.sqrt(rng.random(K)); th = 2 * pi * rng.random(K); ph = np.exp(2j * pi * rng.random(K))
        amp = sum(ph[i] * H.amp_coherent(gw, hbar, r_[i] * np.cos(th[i]), r_[i] * np.sin(th[i])) for i in range(K))
        vals.append(M_grid(gw, H.husimi_from_amp(gw, hbar, amp)))
    fam[f"K={K},R={R}"] = vals
res["random_phase"] = fam
print("random", fam, time.time() - t0, flush=True)


# torus third moment
def M_torus(c, tau, M=None, G=None, power=3, eps_rel=0.0, off=0.37):
    N = len(c)
    if M is None:
        M = int(np.ceil(np.sqrt(22 * N * max(abs(tau) ** 2 / tau.imag, 1 / tau.imag)))) + 2
    if G is None:
        G = max(128, 4 * M + 8)
    L, B, A = T.lattice(tau, N, hbar)
    chi = T.chi_table(np.asarray(c, complex), M)
    m = np.arange(-M, M + 1)
    MM, NN = np.meshgrid(m, m, indexing="ij")
    Kq = MM * B[0, 0] + NN * B[0, 1]; Kp = MM * B[1, 0] + NN * B[1, 1]
    coef = chi / A * np.exp(-s2 * (Kq ** 2 + Kp ** 2) / 2)
    coef = coef * np.exp(2j * np.pi * (MM + 0.618 * NN) * off / G)
    def synth(cf):
        F = np.zeros((G, G), complex); np.add.at(F, (MM % G, NN % G), cf)
        return np.fft.ifft2(F) * G * G
    rho = synth(coef).real; gq = synth(1j * Kq * coef).real; gp = synth(1j * Kp * coef).real
    ok = rho > 1e-12 * rho.mean()
    a = np.where(ok, np.sqrt(gq ** 2 + gp ** 2) / np.where(ok, rho, 1), 0)
    J = s2 * np.sum(rho * a ** 2) / rho.sum()
    if eps_rel > 0:
        return float(s2 ** (power / 2) * np.sum(np.sqrt(gq ** 2 + gp ** 2) ** power / (rho + eps_rel * rho.max()) ** (power - 1)) / rho.sum()), float(J)
    return float(s2 ** (power / 2) * np.sum(rho * a ** power) / rho.sum()), float(J)

# 6b. random torus states (Gaussian analytic function limit)
fam = {}
for N in (4, 12, 24, 48):
    vals = []
    for s in range(4 if N < 48 else 2):
        c = rng.normal(size=N) + 1j * rng.normal(size=N)
        vals.append(M_torus(c, 1j)[0])
    fam[f"N={N}"] = vals
fam["prediction 3*pi/4"] = 3 * pi / 4
res["random_torus"] = fam
print("random torus", fam, time.time() - t0, flush=True)

# 7a. N = 1: lattice shapes
fam = {}
for x, y in ((0.5, sqrt(3) / 2), (0, 1), (0, 1.5), (0, 2), (0, 3), (0, 4), (0, 6), (0, 8), (0.5, 2), (0.5, 4), (0.25, 1.2)):
    v, J = M_torus([1], complex(x, y), G=384 if y > 3 else 192)
    v2, _ = M_torus([1], complex(x, y), G=384 if y > 3 else 192, off=0.11)
    fam[f"tau={x}+{round(y,3)}i"] = {"M3": v, "M3_other_offset": v2, "J_check": J}
res["torus_N1_shapes"] = fam
print("torus N1", {k: round(v["M3"], 4) for k, v in fam.items()}, flush=True)

# 7b. N = 2..6: maximise over coefficients and shape
fam = {}
for N in (2, 3, 4, 6):
    best = (0, None)
    for s in range(3):
        x0 = np.concatenate([rng.normal(size=2 * N), [rng.uniform(-0.5, 0.5), rng.uniform(0.8, 1.6)]])
        def neg(x):
            tau = complex(x[-2], max(abs(x[-1]), 0.3))
            return -M_torus(x[:N] + 1j * x[N:2 * N], tau, M=12, G=64, eps_rel=1e-3)[0]
        r = minimize(neg, x0, method="Powell", options={"maxfev": 1200, "xtol": 1e-3, "ftol": 1e-6})
        if -r.fun > best[0]:
            best = (-r.fun, r.x)
    x = best[1]; tau = complex(x[-2], max(abs(x[-1]), 0.3))
    v, J = M_torus(x[:N] + 1j * x[N:2 * N], tau, G=256)
    v2, _ = M_torus(x[:N] + 1j * x[N:2 * N], tau, G=256, off=0.11)
    fam[f"N={N}"] = {"max_regularised_objective": best[0], "raw_two_offsets": [v, v2], "J_check": J, "tau": [tau.real, tau.imag]}
    print("torus opt", N, fam[f"N={N}"], time.time() - t0, flush=True)
res["torus_maximised"] = fam

# power checks
pc = {}
pc["claim M3<=1.5"] = {"Fock 1 (exact radial)": res["fock"]["1"], "broken": res["fock"]["1"] > 1.5}
allv = [v for v in res["random_phase"].values()] + [v for k, v in res["random_torus"].items() if k.startswith("N")]
mx = max(max(v) for v in allv)
pc["claim M3<=2.0"] = {"max over random families": mx, "broken": mx > 2.0}
m4 = {}
for n_, h_ in ((351, 0.04), (701, 0.02), (1401, 0.01), (2801, 0.005)):
    gg = H.Grid(n_, h_)     # symmetric grid: the zero at the origin is a grid point and is masked
    m4[f"h={h_}"] = {"Fock1": M_grid(gg, H.husimi_from_amp(gg, hbar, H.amp_fock(gg, hbar, 1)), power=4),
                    "Fock2": M_grid(gg, H.husimi_from_amp(gg, hbar, H.amp_fock(gg, hbar, 2)), power=4)}
pc["claim E|s|^4 bounded"] = {"grid_refinement": m4,
    "Fock2 exact (double zero, finite)": fock_M(2, 4),
    "note": "Fock 1: the radial integrand is ~ 2/r near r = 0, so the integral diverges logarithmically"}
res["power_checks"] = pc
res["time_s"] = time.time() - t0
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "out/third_moment_search.json", "w"), indent=1)
print(json.dumps(pc, indent=1))
