"""Fig. 1 of the paper: the lower bound kappa (J-1)/J of 1 - R against J (d = 2, kappa = 1/4), with the states of the
sharpness construction at sigma = 1e-3 (exact Gaussian formulas, sharp_gauss.mode).
usage: python3 fig_regimes.py <output.pdf>"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sharp_gauss import mode, squeezed, V_for

plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.6})
kap, d, sig = 0.25, 2, 1e-3
fig, ax = plt.subplots(figsize=(3.4, 2.35))
J = np.linspace(1, 2, 200)
ax.axvspan(0, 1, color="0.92", lw=0)
ax.plot([0, 1], [0, 0], color="k", lw=1.2)
ax.plot(J, kap * (J - 1) / J, color="k", lw=1.2)
pts = []
for Jt in (1.1, 1.2, 1.35, 1.5, 1.65, 1.8, 2.0):
    J1, G1 = mode(*squeezed(sig), 1.0, sig)
    J2, G2 = mode(*squeezed(sig, V_for(Jt - J1, sig)), 0.5, sig)
    pts.append((J1 + J2, 1 - (G1 + G2) / (J1 + J2)))
pts = np.array(pts)
ax.plot(pts[:, 0], pts[:, 1], "o", ms=3.2, mfc="white", mec="C3", mew=0.9)
ax.annotate("pure states\n$J=d$", xy=(2, kap / 2), xytext=(1.62, 0.02), fontsize=7, ha="center",
            arrowprops=dict(arrowstyle="->", lw=0.6))
ax.text(0.5, 0.095, "$J\\leq1$:\nclassical laws\nreachable", ha="center", va="center", fontsize=7)
ax.text(1.04, 0.137, "bound $\\kappa_*\\frac{J-1}{J}$ (line)\nstates of Prop. 5 (dots)", ha="left", va="center", fontsize=7)
ax.set_xlim(0, 2.05); ax.set_ylim(-0.01, 0.152)
ax.set_xlabel("Fisher information $J$ of the Husimi function")
ax.set_ylabel("$1-R$ at the cut")
top = ax.secondary_xaxis("top", functions=(lambda x: 2 * np.log(2 / np.maximum(x, 1e-3)),
                                           lambda s: 2 * np.exp(-s / 2)))
top.set_xticks([0, 2 * np.log(2), 2, 4], ["0", "$2\\ln2$", "2", "4"])
top.set_xlabel("$\\Delta S_W$ with $J=d\\,e^{-\\Delta S_W/d}$", fontsize=7)
fig.tight_layout(pad=0.3)
fig.savefig(sys.argv[1])
print("written", sys.argv[1])
