"""Figures of the coupled-pendulum section of SOD-theory (r = 0.9). Data: p1.npz, p3.npz (this folder).
fig_pend_random.pdf : (a) light-damping law, worst-mode SOD error against zeta_b;
                      (b) base forcing errors and modal forcing ratio against length ratio r.
fig_pend_decay.pdf  : (a) NNM backbones and windowed SOD on released decays;
                      (b) relative error, plain, corrected (exact vs encoder), and zero-crossing baseline."""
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

from nld_figstyle import COLORS, REF, AXIS, WIDTH, setup, figure, panel_label, save
import plotprefs as pp

setup(usetex=True)
mpl.rcParams["text.latex.preamble"] = pp.PREAMBLE

FIG = os.path.join(H, "..", "..", "figures")

# ---------- random excitation (fig_pend_random.pdf)
d = np.load(os.path.join(H, "p1.npz"))
zbs, law = d["zbs"], dict(zip(d["law_keys"], d["law"]))
print("cvd_check fig_pend_random:", pp.cvd_check([COLORS[0], COLORS[1], COLORS[3]]))

fig, ax = figure("double", height_mm=96, nrows=1, ncols=2)
A, B = ax
A.loglog(zbs, law["base_0.0"], "-o", color=COLORS[0], lw=1.3, ms=3.2, mfc="none",
         label=r"base, classical ($\gamma=0$)")
A.loglog(zbs, law["base_0.5"], "-s", color=COLORS[1], lw=1.3, ms=3.2, mfc="none",
         label=r"base, $\gamma=0.5$")
A.loglog(zbs, law["iso_0.5"], "--^", color=COLORS[3], lw=1.2, ms=3.4,
         label=r"equal torques, $\gamma=0.5$")
z = np.array([1e-4, 1e-2])
A.loglog(z, 0.6 * law["base_0.0"][0] * (z / zbs[0]) ** 4, ":", color=REF, lw=0.95)
A.loglog(z, 1.6 * law["base_0.5"][0] * (z / zbs[0]) ** 2, ":", color=REF, lw=0.95)
A.text(4e-3, 4e-9, r"$\propto\zeta_{\mathrm{b}}^4$", color=AXIS, fontsize=8)
A.text(1.3e-4, 1e-4, r"$\propto\zeta_{\mathrm{b}}^2$", color=AXIS, fontsize=8)
A.set_xlabel(r"$\zeta_{\mathrm{b}}$")
A.set_ylabel(r"$\max_i|\hat\omega_i/\omega_i-1|$")
A.set_ylim(1e-14, 1.0)
A.legend(frameon=False, fontsize=7.0, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2)
A.text(0.0, 1.03, "(a)", transform=A.transAxes, ha="left", va="bottom")

D = d["design"]   # r, f1, f2, err1, err2, kappa, F22/F11
B.semilogy(D[:, 0], np.abs(D[:, 4]), "o-", color=COLORS[1], lw=1.3, ms=3.8,
           label=r"$|\hat\omega_2/\omega_2-1|$")
B.semilogy(D[:, 0], np.abs(D[:, 3]), "s-", color=COLORS[0], lw=1.3, ms=3.8,
           label=r"$|\hat\omega_1/\omega_1-1|$")
B.axvline(0.9, color=AXIS, ls=":", lw=0.8)
B.text(0.895, 1.1e-4, r"$r=0.9$", fontsize=7.0, color=AXIS, ha="left", va="bottom")
B.set_xlabel(r"length ratio $r=l_2/l_1$ (decreasing)")
B.set_ylabel(r"$|\hat\omega_i/\omega_i-1|$")
B.set_xlim(1.01, 0.74)
B.set_ylim(5e-5, 1.5e-1)

B2 = B.twinx()
slate = "#5C5850"
B2.semilogy(D[1:, 0], D[1:, 6], "^--", color=slate, lw=1.1, ms=3.8,
            label=r"modal forcing ratio $F_{22}/F_{11}$")
B2.set_ylabel(r"modal forcing ratio $F_{22}/F_{11}$", color=slate)
B2.tick_params(axis="y", colors=slate)
B2.spines["right"].set_color(slate)
B2.set_ylim(8e-4, 5e-1)

h1, l1 = B.get_legend_handles_labels()
h2, l2 = B2.get_legend_handles_labels()
B.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.0, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2)
B.text(0.0, 1.03, "(b)", transform=B.transAxes, ha="left", va="bottom")

pp.latexify(fig)
save(fig, "fig_pend_random", outdir=FIG, png=False)
print("Saved fig_pend_random.pdf")

# ---------- free decays (fig_pend_decay.pdf)
d = np.load(os.path.join(H, "p3.npz"))
print("cvd_check fig_pend_decay:", pp.cvd_check([COLORS[0], COLORS[1]]))

fig, ax = figure("double", height_mm=90, nrows=1, ncols=2)
A, B = ax
for m, col in ((1, COLORS[0]), (2, COLORS[1])):
    a1, om = np.degrees(d[f"bb{m}_a1"]), d[f"bb{m}_omega"] / 2 / np.pi
    A.plot(a1, om, "-", color=col, lw=1.35, label=f"NNM{m} backbone")
    R = d[f"nnm{m}_eq_exact"]
    keep = R[:, 0] >= 5                     # RMS amplitude >= 5 deg
    x, ref = R[:, 8], R[:, 7] / 2 / np.pi   # equivalent peak amplitude, weighted backbone ref (Hz)
    for sel, cc in ((keep, col), (~keep, REF)):
        A.plot(x[sel], ref[sel] * (1 + R[sel, 1]), "x", color=cc, ms=4.0, mew=0.85)
        A.plot(x[sel], ref[sel] * (1 + R[sel, 2]), "o", color=cc, ms=3.6, mfc="none", mew=0.85)

    # Panel (b): exact vs encoder vs ZC clearly distinguished
    Re = d[f"nnm{m}_eq_exact"]
    Rq = d[f"nnm{m}_eq_encoder"]
    B.semilogy(Re[:, 8], np.abs(Re[:, 1]), ":", color=col, lw=0.95, marker="x", ms=3.6, mew=0.8,
               label=f"NNM{m}, plain")
    B.semilogy(Re[:, 8], np.abs(Re[:, 2]), "-", color=col, lw=1.2, marker="o", ms=5.0,
               mfc="none", mew=1.0, label=f"NNM{m}, corrected (exact)")
    B.semilogy(Rq[:, 8], np.abs(Rq[:, 2]), "--", color=col, lw=1.0, marker="s", ms=2.6,
               mfc=col, label=f"NNM{m}, corrected (encoder)")
    B.semilogy(Re[:, 8], np.abs(Re[:, 6]), "-.", color=col, lw=0.95, marker="^", ms=3.2,
               mfc="none", mew=0.8, label=f"NNM{m}, zero crossing")

xs = max(np.max(d[f"nnm{m}_eq_exact"][d[f"nnm{m}_eq_exact"][:, 0] < 5, 8], initial=0) for m in (1, 2))
B.axvspan(0, xs + 0.3, color="#E6E6E6", alpha=0.8, lw=0, zorder=0)
A.plot([], [], "x", color=AXIS, ms=4.0, label="windowed SOD, plain")
A.plot([], [], "o", color=AXIS, ms=3.6, mfc="none", label="boundary corrected")
A.set_xlabel(r"equivalent peak amplitude of $\theta_1$ (deg)")
A.set_ylabel("frequency (Hz)")
A.set_xlim(0, 92)
A.legend(frameon=False, fontsize=6.6, loc="lower left", ncol=2, columnspacing=0.9)
panel_label(A, "(a)")

B.set_xlabel(r"equivalent peak amplitude of $\theta_1$ (deg)")
B.set_ylabel(r"$|\hat\omega/\bar\omega-1|$")
B.set_xlim(0, 82)
B.set_ylim(8e-6, 15.0)
B.legend(frameon=False, fontsize=5.9, loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.8)
panel_label(B, "(b)")

pp.latexify(fig)
save(fig, "fig_pend_decay", outdir=FIG, png=False)
print("Saved fig_pend_decay.pdf")

# Note: Section 6.5 (fig_pend_sweep.pdf) is cut from Paper 1.
