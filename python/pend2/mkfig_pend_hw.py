"""Fig. (SOD-NNM / Pendulum hardware): single-pendulum measured decay, 1-DOF ODE fit,
   and sliding 4-period windowed SOD benchmarks on Jason Smith's record (From82_35degCW).
   Data: python/pend2/single_pendulum_hw.npz."""
import os
import sys
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__))
_py_dir = os.path.join(H, "..")
for _p in (os.environ.get("NLD_FIGSTYLE_DIR"),
           H, _py_dir,
           os.path.expanduser("~/Library/CloudStorage/GoogleDrive-chelidze@uri.edu/My Drive/NLD Templates/NLD brand 2026/Figure guide/python")):
    if _p and os.path.isfile(os.path.join(_p, "nld_figstyle.py")) and _p not in sys.path:
        sys.path.insert(0, _p)
        break
if _py_dir not in sys.path:
    sys.path.insert(0, _py_dir)

from nld_figstyle import COLORS, REF, AXIS, WIDTH, DO_NOT_PAIR, setup, figure, panel_label, save
import plotprefs as pp

setup(usetex=True)
mpl.rcParams["text.latex.preamble"] = pp.PREAMBLE

FIG_DIR = os.path.join(H, "..", "..", "figures")
hw = np.load(os.path.join(H, "single_pendulum_hw.npz"))

# Five estimators: COLORS[:5] has zero pairs < 15 dE under deuteranopia, plus distinct markers & linestyles.
ESTS = [
    ("sg_plain",    "SG plain",      COLORS[0], "-",  "o", 3.6, True),
    ("sg_bnd",      "SG boundary",   COLORS[1], "-",  "s", 3.6, False),
    ("cd_plain",    "CD plain",      COLORS[2], "--", "^", 3.8, True),
    ("cd_l3_plain", "CD lag-3",      COLORS[3], "-.", "D", 3.2, True),
    ("zc",          "zero crossing", COLORS[4], ":",  "v", 3.8, False),
]
print("cvd_check fig_pend_hardware:", pp.cvd_check([e[2] for e in ESTS]))

fig, ax = figure("double", height_mm=68, nrows=1, ncols=3)

# --- (a) Measured free decay & envelope vs fitted 1-DOF ODE
A = ax[0]
t = hw["rep_ode_t"]
xm = hw["rep_ode_x_meas"]
xs = hw["rep_ode_x_sim"]
tp_m, pk_m = hw["rep_ode_t_pk_meas"], hw["rep_ode_pk_meas"]
tp_s, pk_s = hw["rep_ode_t_pk_sim"], hw["rep_ode_pk_sim"]

A.plot(t, xm, "-", color="#BFBFBF", lw=0.45, zorder=1, label="measured angle")
A.plot(tp_m, pk_m, "o", color=COLORS[0], ms=2.8, mfc="none", mew=0.8, zorder=3, label="measured envelope")
A.plot(tp_s, pk_s, "-", color=COLORS[1], lw=1.25, zorder=4, label="fitted ODE envelope")
A.set_xlabel(r"time $t$ (s)")
A.set_ylabel(r"angle $\theta$ (deg)")
A.set_xlim(0, t[-1])
A.set_ylim(-86, 102)
A.legend(frameon=False, fontsize=6.5, loc="lower right", ncol=1)
panel_label(A, "(a)")

# Inset zooming into tail waveform agreement
ax_in = A.inset_axes([0.43, 0.60, 0.54, 0.36])
m_in = (t >= 14.0) & (t <= 16.5)
ax_in.plot(t[m_in], xm[m_in], "-", color=COLORS[0], lw=0.9)
ax_in.plot(t[m_in], xs[m_in], "--", color=COLORS[1], lw=0.9)
ax_in.set_xlim(14.0, 16.5)
ax_in.set_ylim(-16.5, 22.0)
ax_in.set_xticks([14, 15, 16])
ax_in.set_yticks([-15, 0, 15])
ax_in.tick_params(labelsize=6, length=2)
ax_in.text(0.95, 0.92, r"14--16.5\,s", transform=ax_in.transAxes, fontsize=5.8, ha="right", va="top")

# --- (b) Windowed frequency estimates vs ideal pendulum backbone
B = ax[1]
bb_A = hw["bb_A_deg"]
bb_f = hw["bb_f_Hz"]
m_bb = bb_A <= 82.0
B.plot(bb_A[m_bb], bb_f[m_bb], "-", color=AXIS, lw=1.1, zorder=2, label=r"$f_{\mathrm{ideal}}$")

Astar = hw["rep_meta"][:, 1]
f_id = hw["rep_meta"][:, 2]
for key, lab, col, ls, mk, ms, hollow in ESTS:
    y = hw[f"rep_{key}"]
    B.plot(Astar, y, ls=ls, color=col, marker=mk, ms=ms,
           mfc="none" if hollow else col, mew=0.85, lw=1.0, label=lab)

B.set_xlabel(r"equivalent peak amplitude $A^*$ (deg)")
B.set_ylabel("frequency (Hz)")
B.set_xlim(5, 80)
B.set_ylim(1.36, 1.635)
B.legend(frameon=False, fontsize=6.2, loc="upper right", ncol=1, handlelength=1.8)
panel_label(B, "(b)")

# --- (c) Relative frequency error |omega_hat / omega_bar - 1|
C = ax[2]
for key, lab, col, ls, mk, ms, hollow in ESTS:
    err = np.abs(hw[f"rep_{key}"] / f_id - 1.0)
    C.semilogy(Astar, err, ls=ls, color=col, marker=mk, ms=ms,
               mfc="none" if hollow else col, mew=0.85, lw=1.0, label=lab)

C.set_xlabel(r"equivalent peak amplitude $A^*$ (deg)")
C.set_ylabel(r"$|\hat\omega/\bar\omega - 1|$")
C.set_xlim(5, 80)
C.set_ylim(1.5e-5, 2.2e-1)
C.annotate(r"$\approx 11\times$ lower" + "\nboundary error",
           xy=(Astar[4], np.abs(hw["rep_sg_bnd"][4] / f_id[4] - 1)),
           xytext=(24, 3.2e-5), fontsize=6.3, color=COLORS[1],
           arrowprops=dict(arrowstyle="->", color=COLORS[1], lw=0.7))
C.annotate("quantization\nbias removed",
           xy=(Astar[0 - 1], np.abs(hw["rep_cd_l3_plain"][-1] / f_id[-1] - 1)),
           xytext=(24, 8.5e-2), fontsize=6.3, color=COLORS[3],
           arrowprops=dict(arrowstyle="->", color=COLORS[3], lw=0.7))
panel_label(C, "(c)")

pp.latexify(fig)
save(fig, "fig_pend_hardware", outdir=FIG_DIR, png=False)
print("Saved fig_pend_hardware.pdf")
