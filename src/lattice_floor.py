"""Task D: can pure states above the cut (eta < 1) push the per-mode information J below 1?

Search plan (written before the runs; see the report):
  eta in {0.999, 0.99, 0.9, 0.7, 0.5, 0.3}, hbar = 1, one mode.
  families: squeezed Gaussians (closed form); Fock 0..12; cats |a> + e^{i phi}|-a>
  (a = 1, 2, 3; phi = 0, pi, pi/2) and asymmetric c|a> + |-a> (c = 2i, 0.5, 3);
  random-phase superpositions of K coherent states uniform in a disc of radius R
  (K = 20, 60, 120; R = 3, 5, 7; 3 seeds); combs: a line of coherent states spaced D
  along q with a Gaussian envelope (D = 1.5..4), and a triangular lattice of coherent
  states with a Gaussian envelope (spacing chosen so the cell area is a/(2 pi hbar) =
  0.6..1.6, phase patterns: equal, checkerboard, (-1)^{mn}); a local optimiser over the
  first 16 Fock coefficients (complex).
  Separately (torus_lll.py): the spread-out limit, pure states on a phase-space torus.
Power checks: the same evaluation must break (i) "every mixed state has J >= 1" and
(ii) "at eta = 0.3 every pure state has J >= 1.2".
Writes out/lattice_floor.json.
"""
import json, sys, time
import numpy as np
from math import sqrt, pi
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import husimi1d as H
import torus_lll as T

hbar = 1.0
ETAS = (0.999, 0.99, 0.9, 0.7, 0.5, 0.3)
g = H.Grid(1001, 0.05)
rng = np.random.default_rng(20261218)
res = {"etas": ETAS, "families": {}, "notes": {}}

def Qamp(amp):
    return H.husimi_from_amp(g, hbar, amp)

def coh(q0, p0):
    return H.amp_coherent(g, hbar, q0, p0)

def record(fam, label, Q):
    d = res["families"].setdefault(fam, {})
    d[label] = {str(e): H.J_of_Q(g, hbar, e, Q) for e in ETAS}

t0 = time.time()
# --- squeezed Gaussians: closed form, minimum over r in [0, 12]
rr = np.linspace(0, 12, 6001)
res["families"]["squeezed Gaussian (closed form)"] = {
    "inf over r": {str(e): float(H.J_gauss_squeezed(e, rr).min()) for e in ETAS}}
# --- Fock
for n in range(13):
    record("Fock", f"n={n}", Qamp(H.amp_fock(g, hbar, n)))
# --- cats and asymmetric superpositions
for a in (1.0, 2.0, 3.0):
    q0 = a * sqrt(2 * hbar)
    for name, c in (("even", 1), ("odd", -1), ("i", 1j), ("2i", 2j), ("0.5", 0.5), ("3", 3.0)):
        record("cat / asymmetric", f"alpha={a}, |a>+({name})|-a>", Qamp(coh(q0, 0) + c * coh(-q0, 0)))
# --- random-phase superpositions of K coherent states in a disc of radius R
for K in (20, 60, 120):
    for R in (3.0, 5.0, 7.0):
        for seed in range(3):
            r_ = R * np.sqrt(rng.random(K)); th = 2 * pi * rng.random(K)
            ph = np.exp(2j * pi * rng.random(K))
            amp = sum(ph[i] * coh(r_[i] * np.cos(th[i]), r_[i] * np.sin(th[i])) for i in range(K))
            record("random-phase superposition", f"K={K},R={R},seed={seed}", Qamp(amp))
# --- combs
for D in (1.5, 2.0, 2.5, 3.0, 4.0):
    for Lenv in (4.0, 8.0):
        ks = np.arange(-int(3 * Lenv / D) - 1, int(3 * Lenv / D) + 2)
        amp = sum(np.exp(-(k * D) ** 2 / (2 * Lenv ** 2)) * coh(k * D, 0.0) for k in ks)
        record("comb (line)", f"D={D},Lenv={Lenv}", Qamp(amp))
for area in (0.6, 0.8, 1.0, 1.2, 1.6):
    a_cell = area * 2 * pi * hbar
    sp = sqrt(2 * a_cell / sqrt(3))                       # triangular lattice spacing
    for Lenv in (3.0, 5.0):
        for pat in ("equal", "checker", "(-1)^mn"):
            amp = 0
            M = int(3 * Lenv / sp) + 2
            for m in range(-M, M + 1):
                for n in range(-M, M + 1):
                    x = sp * (m + 0.5 * n); y = sp * (sqrt(3) / 2) * n
                    w = np.exp(-(x * x + y * y) / (2 * Lenv ** 2))
                    if w < 1e-6:
                        continue
                    s = 1 if pat == "equal" else ((-1) ** (m + n) if pat == "checker" else (-1) ** (m * n))
                    amp = amp + s * w * coh(x, y)
            record("comb (triangular lattice)", f"area={area},Lenv={Lenv},{pat}", Qamp(amp))
res["notes"]["time_families_s"] = time.time() - t0

# --- local optimiser over Fock coefficients (small grid), per eta
from scipy.optimize import minimize
gs = H.Grid(301, 0.07)
def J_fock(x, eta, nmax=16):
    c = x[:nmax] + 1j * x[nmax:]
    Q = H.husimi_from_amp(gs, hbar, H.amp_fock_sum(gs, hbar, c))
    return H.J_of_Q(gs, hbar, eta, Q)
opt = {}
for e in (0.9, 0.7, 0.5, 0.3):
    best = (np.inf, None)
    for s in range(3):
        x0 = rng.normal(size=32)
        r = minimize(J_fock, x0, args=(e,), method="L-BFGS-B", options={"maxiter": 150})
        if r.fun < best[0]:
            best = (float(r.fun), r.x)
    c = best[1][:16] + 1j * best[1][16:]; c = c / np.linalg.norm(c)
    # re-evaluate on the fine grid
    Qf = H.husimi_from_amp(g, hbar, H.amp_fock_sum(g, hbar, c))
    opt[str(e)] = {"J_small_grid": best[0], "J_fine_grid": H.J_of_Q(g, hbar, e, Qf),
                   "Fock_weights": [round(float(abs(v) ** 2), 4) for v in c]}
res["fock_optimiser"] = opt
res["notes"]["time_total_s"] = time.time() - t0

# --- spread-out limit: torus pure states (triangular lattice of Husimi zeros, N = 1)
tri = np.exp(1j * pi / 3)
res["torus_floor"] = {
    "triangular N=1": {str(e): T.J_torus([1], tri, e) for e in ETAS + (0.95, 0.8, 0.6, 0.4, 0.2)},
    "square N=1": {str(e): T.J_torus([1], 1j, e) for e in ETAS},
}

# --- summary: minimum per family and eta
summ = {}
for fam, d in res["families"].items():
    summ[fam] = {}
    for e in ETAS:
        vals = {k: v[str(e)] for k, v in d.items()}
        k = min(vals, key=vals.get)
        summ[fam][str(e)] = {"min_J": vals[k], "state": k}
res["summary_min"] = summ

# --- power checks
mix_spread = []
for R in (3.0, 6.0):
    K = 60
    r_ = R * np.sqrt(rng.random(K)); th = 2 * pi * rng.random(K)
    Q = sum(Qamp(coh(r_[i] * np.cos(th[i]), r_[i] * np.sin(th[i]))) for i in range(K)) / K
    mix_spread.append({str(e): H.J_of_Q(g, hbar, e, Q) for e in (1.0, 0.7, 0.3)})
allJ03 = [v["0.3"] for d in res["families"].values() for v in d.values() if "0.3" in v]
res["power_checks"] = {
    "claim_i_every_mixed_state_J>=1": {"counterexamples": mix_spread,
                                        "broken": bool(min(min(m.values()) for m in mix_spread) < 1)},
    "claim_ii_eta0.3_every_pure_state_J>=1.2": {"min_over_searched_pure_states": float(min(allJ03)),
                                                 "broken": bool(min(allJ03) < 1.2)},
}
with open(sys.argv[1] if len(sys.argv) > 1 else "out/lattice_floor.json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res["summary_min"], indent=1))
print(json.dumps(res["torus_floor"], indent=1))
print(json.dumps(res["fock_optimiser"], indent=1))
print(json.dumps(res["power_checks"], indent=1))
print(res["notes"])
