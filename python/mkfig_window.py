"""Fig. (SOD-theory): finite-window bias vs window length (undamped 3-DOF, 20 ICs per point).
   SOD, symmetric boundary correction (Eq. symcorr), exact non-symmetric reference; fraction of
   non-positive-definite symmetric corrections. Data: figdata_A.npz['t3']."""
import os
import sys
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
for _p in (os.environ.get("NLD_FIGSTYLE_DIR"),
           H,
           os.path.expanduser("~/Library/CloudStorage/GoogleDrive-chelidze@uri.edu/My Drive/NLD Templates/NLD brand 2026/Figure guide/python")):
    if _p and os.path.isfile(os.path.join(_p, "nld_figstyle.py")) and _p not in sys.path:
        sys.path.insert(0, _p)
        break
if H not in sys.path:
    sys.path.insert(0, H)

from nld_figstyle import COLORS, REF, AXIS, WIDTH, setup, figure, save
from nld_figlayout import bar_safe
import plotprefs as pp

setup(usetex=True)
mpl.rcParams["text.latex.preamble"] = pp.PREAMBLE

t3 = np.load(os.path.join(H, "figdata_A.npz"))["t3"]
L = t3[:, 0]

print("cvd_check fig_window:", pp.cvd_check([COLORS[0], COLORS[1], COLORS[3]]))

fig, ax = figure(width=120, height_mm=78)
ax.loglog(L, t3[:, 1], "o-", color=COLORS[0], ms=3.8, lw=1.25, label="SOD")
ax.loglog(L, t3[:, 2], "s-", color=COLORS[1], ms=3.8, lw=1.25, label="symmetric correction")
ax.loglog(L, t3[:, 3], "--", color=REF, lw=1.1, label="non-symmetric reference (not SOD)")
ax.set_xlabel(r"window length $T_{\mathrm{w}}/T_1$")
ax.set_ylabel("median worst-mode error")
ax.set_ylim(1e-8, 2.0)

ax2 = ax.twinx()
bar_col = bar_safe([COLORS[3]])[0]
ax2.bar(L, t3[:, 4], width=0.18 * L, color=bar_col, alpha=0.30, edgecolor="none",
        label="fraction not positive definite")
ax2.set_ylim(0.0, 1.05)
ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax2.set_ylabel("fraction not positive definite", color=bar_col)
ax2.tick_params(axis="y", colors=bar_col)
ax2.spines["right"].set_color(bar_col)

h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.2, loc="center right", bbox_to_anchor=(0.98, 0.44))

pp.latexify(fig)
save(fig, "fig_window", outdir=os.path.join(H, "..", "figures"), png=False)
print("Saved fig_window.pdf")
