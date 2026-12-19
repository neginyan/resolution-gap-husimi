"""Theorems M, T and the inequality used for B3, for all density operators.
hbar = 1, one mode, sigma^2 = 1/2 at eta = 1.
For every mixed state Q = sum p_j Q_j we check
  (M)  min over the grid of  R_a[Q] - Q (1 + |s~|^2/(1+a))     (relative to max Q), a = 0.5, 1, 2
  (T)  E_Q|s~|^3 <= sum_j p_j E_{Q_j}|s~_j|^3 <= C_1
  (K)  min of  Lap Q + 2 Q - |grad Q|^2/Q                       (relative to max Q)
  (eta) E|s~|^3 at eta = 0.9, 0.7, 0.4 against min(eta^-1.5 C_1, (1-eta)^-1.5 E|N(0,I_2)|^3)
Writes out/mixtures_check.json."""
import json, sys
import numpy as np
from math import sqrt, pi, gamma
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import husimi1d as H

C1 = 5.594052343240452
G3 = 2 ** 1.5 * gamma(2.5)          # E|N(0,I_2)|^3
hbar = 1.0


class SGrid(H.Grid):
    def __init__(self, n, h, off=(0.37, 0.21)):
        super().__init__(n, h)
        self.Q = self.Q + off[0] * h; self.P = self.P + off[1] * h


g = SGrid(1601, 0.025)   # 40 units wide: the lattice states need it (wrap-around)
lap = lambda f: np.real(np.fft.ifft2(-(g.KQ ** 2 + g.KP ** 2) * np.fft.fft2(f)))
rng = np.random.default_rng(26)


def M3(Q, s2=0.5):
    gq, gp = H.grad(g, Q)
    m = Q > 1e-9 * Q.max()
    a = np.where(m, np.sqrt(gq ** 2 + gp ** 2) / np.where(m, Q, 1), 0)
    return float(s2 ** 1.5 * np.sum(Q * a ** 3) * g.h ** 2), float(s2 * np.sum(Q * a ** 2) * g.h ** 2)


def checks(comps, p):
    p = np.asarray(p, float); p = p / p.sum()
    Qs = [H.husimi_from_amp(g, hbar, c) for c in comps]
    Q = sum(pj * Qj for pj, Qj in zip(p, Qs))
    gq, gp = H.grad(g, Q)
    m = Q > 1e-8 * Q.max()
    Qs_ = np.where(m, Q, 1)
    s2abs = 0.5 * (gq ** 2 + gp ** 2) / Qs_ ** 2          # |s~|^2
    out = {}
    for a in (0.5, 1.0, 2.0):
        Ra = (1 + a) / a * H.smooth(g, Q, 1 / a)
        out[f"M_slack_a={a}"] = float(np.min(np.where(m, Ra - Q * (1 + s2abs / (1 + a)), np.inf)) / Q.max())
    K = lap(Q) + 2 * Q - (gq ** 2 + gp ** 2) / Qs_
    out["K_slack"] = float(np.min(np.where(m, K, np.inf)) / Q.max())
    out["K_mean_gap (int of slack)"] = float(np.sum(np.where(m, K, 0)) * g.h ** 2)
    m3, J = M3(Q)
    comp = [M3(Qj)[0] for Qj in Qs]
    out.update({"J": J, "M3": m3, "sum p_j M3_j": float(np.dot(p, comp)), "C_1": C1})
    for eta in (0.9, 0.7, 0.4):
        s2 = 0.5 / eta
        rho = np.maximum(H.smooth(g, Q, s2 - 0.5), 0)
        out[f"M3_eta={eta}"] = M3(rho, s2)[0]
        out[f"bound_eta={eta}"] = min(eta ** -1.5 * C1, (1 - eta) ** -1.5 * G3)
    return out


coh = lambda q0, p0: H.amp_coherent(g, hbar, q0, p0)
fock = lambda n: H.amp_fock(g, hbar, n)
res = {"families": {}}
F = res["families"]
# 1. random Fock mixtures
for rank in (2, 4, 8):
    for s in range(4):
        ns = rng.choice(12, size=rank, replace=False)
        F[f"Fock mixture rank {rank}, seed {s}"] = checks([fock(int(n)) for n in ns], rng.random(rank))
# 2. thermal
for nbar in (0.1, 1.0, 5.0):
    nmax = int(12 + 8 * nbar)
    w = np.array([(nbar / (1 + nbar)) ** n for n in range(nmax)])
    F[f"thermal nbar={nbar}"] = checks([fock(n) for n in range(nmax)], w)
# 3. tiny admixture to a pure state with zeros
pure = fock(0) + 2j * fock(3)
for pmix in (1e-1, 1e-3, 1e-6):
    F[f"(|0>+2i|3>) + {pmix} |1><1|"] = checks([pure, fock(1)], [1 - pmix, pmix])
# 4. a pure state and its slightly displaced copy
for dq in (0.05, 0.2, 1.0):
    a1 = fock(1)
    a2 = H.amp_fock(g, hbar, 1) * 0
    # displaced Fock 1: <z|D(dq)|1> = <z - dq|1> up to a phase: recompute on a shifted grid
    gs = SGrid(1601, 0.025, (0.37 - dq / 0.025, 0.21))
    a2 = H.amp_fock(gs, hbar, 1)
    F[f"Fock 1 mixed with its copy displaced by {dq}"] = checks([a1, a2], [0.5, 0.5])
# 5. two lattice superpositions (dense zeros) mixed
sp = sqrt(2 * (2 * pi) / sqrt(3))
def lattice(shift=(0.0, 0.0), Lenv=3.0):
    amp = 0
    M = int(3.2 * Lenv / sp) + 2
    for m_ in range(-M, M + 1):
        for n_ in range(-M, M + 1):
            x = sp * (m_ + 0.5 * n_) + shift[0]; y = sp * (sqrt(3) / 2) * n_ + shift[1]
            w = np.exp(-(x * x + y * y) / (2 * Lenv ** 2))
            if w > 1e-7:
                amp = amp + (-1) ** (m_ * n_) * w * coh(x, y)
    return amp
L1, L2 = lattice(), lattice((0.7, 0.4))
F["triangular lattice superposition (pure)"] = checks([L1], [1.0])
F["two shifted lattice superpositions, equal weights"] = checks([L1, L2], [0.5, 0.5])
# 6. dephased cat: (1-l)|cat><cat| + l * (|a><a| + |-a><-a|)/2
a0 = 2.0 * sqrt(2)
cat = coh(a0, 0) + coh(-a0, 0)
for lam in (0.0, 0.5, 0.99):
    F[f"dephased cat alpha=2, lambda={lam}"] = checks([cat, coh(a0, 0), coh(-a0, 0)], [1 - lam, lam / 2, lam / 2])

# summaries and power checks
vals = list(F.values())
res["summary"] = {
    "min M slack (all a)": min(min(v[k] for k in v if k.startswith("M_slack")) for v in vals),
    "min K slack": min(v["K_slack"] for v in vals),
    "max M3": max(v["M3"] for v in vals),
    "max (M3 - sum p_j M3_j)": max(v["M3"] - v["sum p_j M3_j"] for v in vals),
    "max J": max(v["J"] for v in vals),
    "max M3_eta / bound": max(v[f"M3_eta={e}"] / v[f"bound_eta={e}"] for v in vals for e in (0.9, 0.7, 0.4)),
}
# power checks
Qc = H.husimi_from_amp(g, hbar, coh(0.3, -0.2))
gq, gp = H.grad(g, Qc); m = Qc > 1e-8 * Qc.max()
s2abs = np.where(m, 0.5 * (gq ** 2 + gp ** 2) / np.where(m, Qc, 1) ** 2, 0)
Ra = 2.0 * H.smooth(g, Qc, 1.0)
res["power_checks"] = {
    "M with 0.9 R_a (coherent state)": {"min slack": float(np.min(np.where(m, 0.9 * Ra - Qc * (1 + s2abs / 2), np.inf)) / Qc.max())},
    "M3 <= 1.2 for all mixtures": {"min M3 found": min(v["M3"] for v in vals), "broken": max(v["M3"] for v in vals) > 1.2},
    "J >= 0.9 for all mixtures": {"min J found": min(v["J"] for v in vals), "broken": min(v["J"] for v in vals) < 0.9},
    "(K) is an equality for mixtures": {"max integrated gap": max(v["K_mean_gap (int of slack)"] for v in vals)},
}
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "out/mixtures_check.json", "w"), indent=1)
print(json.dumps(res["summary"], indent=1)); print(json.dumps(res["power_checks"], indent=1))
