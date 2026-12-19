"""Fig. 2 of the paper: (1 - R) - kappa (J-1)/J against sigma for the sharpness construction (d = 2,
V = cos q1 + cos(q2)/2, kappa = 1/4): exact Gaussian formulas for 1 - Gamma_lin/J (lines) and the Schroedinger
equation (markers, out/sharp_schroedinger.json).
usage: python3 fig_sharp.py ../out/sharp_schroedinger.json <output.pdf>"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sharp_gauss import mode, squeezed, V_for

plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.6})
sch = json.load(open(sys.argv[1]))["d2"]
fig, ax = plt.subplots(figsize=(3.4, 2.45))
sigs = np.logspace(-5, -1, 60)
styles = {2.0: ("C0", "o"), 1.5: ("C1", "s"), 1.2: ("C2", "^")}
for Jt, (c, mk) in styles.items():
    y = []
    for s in sigs:
        J1, G1 = mode(*squeezed(s), 1.0, s)
        J2, G2 = mode(*squeezed(s, V_for(Jt - J1, s)), 0.5, s)
        J = J1 + J2
        y.append((1 - (G1 + G2) / J) - 0.25 * (J - 1) / J)
    ax.loglog(sigs, y, color=c, lw=1.0, label="$J=%g$" % Jt)
    pts = [(r["sigma"], r["diff_over_sigma"] * r["sigma"]) for r in sch if abs(r["J_target"] - Jt) < 1e-9]
    if pts:
        pts = np.array(pts)
        ax.loglog(pts[:, 0], pts[:, 1], mk, color=c, ms=4, mfc="white", mew=0.9)
ax.loglog(sigs, 1.0 * sigs, "k--", lw=0.7)
ax.text(2e-4, 1.0e-4, "slope 1", fontsize=7, rotation=27)
ax.set_xlabel("resolution $\\sigma$  ($\\eta=1$)")
ax.set_ylabel("$(1-R)-\\kappa_*(J-1)/J$")
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(pad=0.3)
fig.savefig(sys.argv[2])
print("written", sys.argv[2])
