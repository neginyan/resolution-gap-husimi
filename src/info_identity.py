"""Task A: the Fisher information of the Husimi function.

(1) J = 1 for pure one-mode states at the Husimi scale (eta = 1); mixtures below 1.
(2) the local identity |grad Q|^2/Q = Lap Q + (2/hbar) Q, pointwise.
(3) squeezed Gaussian pure states at eta < 1 (numerically through the Fock expansion
    and by the closed form), and general multimode Gaussian pure states (closed form,
    random symplectic matrices, entangled included), along random complex directions.
Writes out/info_identity.json.
"""
import json, sys
import numpy as np
from math import factorial, sqrt, cosh, tanh, pi
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import husimi1d as H

hbar = 1.0
g = H.Grid(1201, 0.015)
res = {"grid": {"n": 1201, "h": 0.015, "hbar": hbar}}

def Q_of(amp):
    return H.husimi_from_amp(g, hbar, amp)

# --- pure states at eta = 1
pure = {}
for n in (0, 1, 3, 6):
    pure[f"Fock {n}"] = Q_of(H.amp_fock(g, hbar, n))
a = 2.0 * sqrt(2 * hbar)          # alpha = 2  <->  q0 = 2 sqrt(2 hbar)
cp = H.amp_coherent(g, hbar, a, 0.0)
cm = H.amp_coherent(g, hbar, -a, 0.0)
pure["even cat alpha=2"] = Q_of(cp + cm)
pure["|2> + 2i|-2>"] = Q_of(cp + 2j * cm)
pure["|0> + 2i|3>"] = Q_of(H.amp_fock(g, hbar, 0) + 2j * H.amp_fock(g, hbar, 3))
rng = np.random.default_rng(1)
c = rng.normal(size=8) + 1j * rng.normal(size=8)
pure["random Fock 0..7"] = Q_of(H.amp_fock_sum(g, hbar, c))
res["pure_eta1"] = {k: H.fisher_J(g, Q, hbar / 2) for k, Q in pure.items()}

# --- mixtures at eta = 1
mixed = {
    "1/2(|2><2| + |-2><-2|)": 0.5 * (Q_of(cp) + Q_of(cm)),
    "1/4 sum_{n<4} |n><n|": sum(Q_of(H.amp_fock(g, hbar, n)) for n in range(4)) / 4,
}
res["mixed_eta1"] = {k: H.fisher_J(g, Q, hbar / 2) for k, Q in mixed.items()}

# --- local identity, worst relative error on the region where Q > 1e-8 max
def lap(f):
    F = np.fft.fft2(f)
    return np.real(np.fft.ifft2(-(g.KQ ** 2 + g.KP ** 2) * F))
loc = {}
for k in ("Fock 3", "|2> + 2i|-2>", "random Fock 0..7"):
    Q = pure[k]
    gq, gp = H.grad(g, Q)
    m = Q > 1e-8 * Q.max()
    lhs = (gq ** 2 + gp ** 2)[m] / Q[m]
    rhs = lap(Q)[m] + (2 / hbar) * Q[m]
    loc[k] = float(np.max(np.abs(lhs - rhs)) / np.max(np.abs(rhs)))
res["local_identity_max_rel_err"] = loc

# --- squeezed vacuum through its Fock expansion, at several eta
def squeezed_coeffs(r, nmax=700):
    from math import lgamma, log, exp
    c = np.zeros(nmax, complex)
    for k in range(nmax // 2):
        if r == 0 and k > 0: break
        lc = (k * log(tanh(r)) if r > 0 else 0.0) + 0.5 * lgamma(2 * k + 1) - k * log(2) - lgamma(k + 1)
        c[2 * k] = (-1) ** k * exp(lc)
    return c / sqrt(cosh(r))
sq = {}
gw = H.Grid(1201, 0.04)   # wider box: the squeezed states are broad in one direction
for r in (0.0, 0.5, 1.0, 1.5):
    Q = H.husimi_from_amp(gw, hbar, H.amp_fock_sum(gw, hbar, squeezed_coeffs(r)))
    for eta in (1.0, 0.7, 0.4):
        sq[f"r={r},eta={eta}"] = {"numeric": H.J_of_Q(gw, hbar, eta, Q),
                                  "closed_form": float(H.J_gauss_squeezed(eta, r))}
res["squeezed_check"] = sq
rr = np.linspace(0, 12, 4001)
res["squeezed_min_over_r"] = {str(eta): {"min": float(H.J_gauss_squeezed(eta, rr).min()),
                                         "at_r=0": float(H.J_gauss_squeezed(eta, 0.0)),
                                         "2/(1+eta)": 2 / (1 + eta)}
                              for eta in (1.0, 0.9, 0.7, 0.5, 0.4, 0.3)}

# --- multimode Gaussian pure states: J along complex directions, closed form
def rand_symplectic(d, rng, scale):
    Om = np.block([[np.zeros((d, d)), np.eye(d)], [-np.eye(d), np.zeros((d, d))]])
    A = rng.normal(size=(2 * d, 2 * d)) * scale
    Hm = A + A.T                         # symmetric -> Hamiltonian matrix Om H
    from scipy.linalg import expm
    S = expm(Om @ Hm)
    return S, Om
def J_dirs(S, eta, dirs, d):
    G = S @ S.T                           # Wigner covariance / (hbar/2)
    F = np.linalg.inv(np.eye(2 * d) + eta * G)   # sigma^2 * Fisher matrix
    out = []
    for u in dirs:                        # complex unit vector in C^d
        x1 = np.concatenate([u.real, u.imag]); x2 = np.concatenate([-u.imag, u.real])
        out.append(x1 @ F @ x1 + x2 @ F @ x2)
    return np.array(out)
mm = {}
for d in (2, 3, 4):
    worst = {eta: [np.inf, -np.inf] for eta in (1.0, 0.9, 0.7, 0.5, 0.3)}
    for trial in range(400):
        S, Om = rand_symplectic(d, rng, scale=rng.uniform(0.05, 0.8))
        dirs = [np.eye(d)[a].astype(complex) for a in range(d)]
        for _ in range(6):
            u = rng.normal(size=d) + 1j * rng.normal(size=d); dirs.append(u / np.linalg.norm(u))
        for eta in worst:
            J = J_dirs(S, eta, dirs, d)
            worst[eta][0] = min(worst[eta][0], J.min()); worst[eta][1] = max(worst[eta][1], J.max())
    mm[f"d={d}"] = {str(e): {"min_J": float(v[0]), "max_J": float(v[1]), "2/(1+eta)": 2 / (1 + e)}
                    for e, v in worst.items()}
# two-mode squeezed vacuum, closed form (J along mode a is the same for a = 1, 2)
def tmsv(r):
    c, s = np.cosh(r), np.sinh(r)
    Z = np.diag([1, -1])
    return np.block([[c * np.eye(2), s * Z], [s * Z, c * np.eye(2)]])  # in (q1,p1,q2,p2)
tm = {}
for r in (0.5, 1.0, 2.0, 4.0):
    S = tmsv(r)
    P = np.zeros((4, 4)); P[[0, 2, 1, 3], [0, 1, 2, 3]] = 1   # (q1,p1,q2,p2) -> (q1,q2,p1,p2)
    Sq = P.T @ S @ P
    tm[str(r)] = {str(e): float(J_dirs(Sq, e, [np.array([1, 0], complex)], 2)[0])
                  for e in (1.0, 0.7, 0.3)}
mm["two_mode_squeezed_vacuum_J_mode1"] = tm
res["multimode_gaussian"] = mm

with open(sys.argv[1] if len(sys.argv) > 1 else "out/info_identity.json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
