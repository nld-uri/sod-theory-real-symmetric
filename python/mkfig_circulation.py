"""Fig. circulation (signs of the plane basis fixed so the 3-D view is machine independent):
   real mode = line (S=0); complex mode = swept ellipse (S rank 2 in span(p, r))."""
import os
import sys
import numpy as np
from scipy.linalg import eig
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

H = os.path.dirname(os.path.abspath(__file__))
for _p in (os.environ.get("NLD_FIGSTYLE_DIR"),
           H,
           os.path.expanduser("~/Library/CloudStorage/GoogleDrive-chelidze@uri.edu/My Drive/NLD Templates/NLD brand 2026/Figure guide/python")):
    if _p and os.path.isfile(os.path.join(_p, "nld_figstyle.py")) and _p not in sys.path:
        sys.path.insert(0, _p)
        break
if H not in sys.path:
    sys.path.insert(0, H)

from nld_figstyle import COLORS, REF, AXIS, WIDTH, setup, save
import plotprefs as pp

setup(usetex=True)
mpl.rcParams["text.latex.preamble"] = pp.PREAMBLE

print("cvd_check fig_circulation:", pp.cvd_check([COLORS[0], COLORS[1], COLORS[3]]))


def orbit(M, K, C, t, mode=0):
    n = len(M)
    Mi = np.linalg.inv(M)
    A = np.block([[np.zeros((n, n)), np.eye(n)], [-Mi @ K, -Mi @ C]])
    s, V = eig(A)
    k = [i for i in np.argsort(abs(s)) if s[i].imag > 0][mode]
    X = (np.exp(s[k] * t)[:, None] * V[:n, k][None, :]).real
    return X, V[:n, k], s[k]


M2 = np.eye(2)
K2 = np.array([[2.0, -0.25], [-0.25, 2.3]])
t = np.linspace(0, 14, 4001)

fig = plt.figure(figsize=(WIDTH["double"] / 25.4, 68 / 25.4))
ax1 = fig.add_subplot(1, 3, 1)
ax2 = fig.add_subplot(1, 3, 2)
ax3 = fig.add_subplot(1, 3, 3, projection="3d")

X, phi, s = orbit(M2, K2, 0.05 * K2, t)
ax1.plot(X[:, 0], X[:, 1], "-", color=COLORS[0], lw=1.2)
ax1.set_title(r"classical: $\bm{S}=\mathbf{0}$", fontsize=9)

X, phi, s = orbit(M2, K2, np.diag([0.25, 0.0]), t)
th = 0.5 * np.angle(np.sum(phi ** 2))
phi = phi * np.exp(-1j * th)
X = (np.exp(s * t)[:, None] * phi[None, :]).real
phi = phi * 0.9 * np.max(abs(X)) / np.max(abs(phi))
T = 2 * np.pi / s.imag
m = t <= T
ax2.fill(np.r_[0, X[m, 0], 0], np.r_[0, X[m, 1], 0], color=COLORS[1], alpha=0.25, lw=0)
ax2.plot(X[:, 0], X[:, 1], "-", color=COLORS[1], lw=1.0)
for v, lab, col, off in [
    (phi.real, r"$\bm{p}$", AXIS, np.array([-0.03, 0.11])),
    (phi.imag, r"$\bm{r}$", COLORS[3], np.array([0.07, -0.05])),
]:
    ax2.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=col, lw=1.2))
    ax2.text(*(v * 1.18 + off), lab, color=col, ha="center", va="center", fontsize=8.5)
ax2.set_title(r"non-classical: $S_{12}\neq 0$", fontsize=9)

for A in (ax1, ax2):
    R = 1.3 * np.max(abs(X))
    A.set_xlim(-R, R)
    A.set_ylim(-R, R)
    A.set_aspect("equal")
    A.set_xlabel(r"$x_1$")
    A.set_ylabel(r"$x_2$")

# 3-DOF chain, dashpot at DOF1
M3 = np.eye(3)
K3 = np.array([[1, 0.03, 0.05], [0.03, 1.06, 0.05], [0.05, 0.05, 1.5]])
t3 = np.linspace(0, 13, 4001)
X, phi, s = orbit(M3, K3, np.diag([0.1, 0, 0]), t3)
th = 0.5 * np.angle(np.sum(phi ** 2))
phi = phi * np.exp(-1j * th)
X = (np.exp(s * t3)[:, None] * phi[None, :]).real
sc = np.max(abs(X))
Q, _ = np.linalg.qr(np.c_[phi.real, phi.imag])
for j in range(2):
    Q[:, j] *= np.sign(Q[np.argmax(abs(Q[:, j])), j])
u, v = np.meshgrid(np.linspace(-0.9, 0.9, 2), np.linspace(-0.9, 0.9, 2))
P = sc * (Q[:, 0][:, None, None] * u + Q[:, 1][:, None, None] * v)
ax3.plot_surface(P[0], P[1], P[2], color=COLORS[1], alpha=0.15, lw=0)
ax3.plot(X[:, 0], X[:, 1], X[:, 2], "-", color=COLORS[1], lw=0.9)
T3 = 2 * np.pi / s.imag
m3 = t3 <= T3
ax3.plot_trisurf(
    np.r_[0, X[m3, 0]], np.r_[0, X[m3, 1]], np.r_[0, X[m3, 2]],
    triangles=[[0, j, j + 1] for j in range(1, m3.sum())],
    color=COLORS[1], alpha=0.20, lw=0,
)
Xc, _, _ = orbit(M3, K3, 0.05 * K3, t3)
Xc = Xc * 0.8 * sc / np.max(abs(Xc))
ax3.plot(Xc[:, 0], Xc[:, 1], Xc[:, 2], "-", color=COLORS[0], lw=1.2)

for _ax in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
    _ax.set_rotate_label(False)
ax3.set_xlabel(r"$x_1$", labelpad=1, rotation=0)
ax3.set_ylabel(r"$x_2$", labelpad=1, rotation=0)
ax3.set_zlabel(r"$x_3$", labelpad=1, rotation=0)
lim = 0.9 * sc
ax3.set_xlim(-lim, lim)
ax3.set_ylim(-lim, lim)
ax3.set_zlim(-lim, lim)
ax3.set_xticks([-0.4, 0.0, 0.4])
ax3.set_yticks([-0.4, 0.0, 0.4])
ax3.set_zticks([-0.4, 0.0, 0.4])
ax3.tick_params(labelsize=6.5, pad=1)
ax3.set_title(r"3-DOF: $\bm{S}$ spans the modal plane", fontsize=9, pad=5)

nrm = np.cross(Q[:, 0], Q[:, 1])
nrm *= np.sign(nrm[2]) if nrm[2] != 0 else 1
TILT, ROT = 50.0, 0.0
r_rad = np.radians
d = np.cos(r_rad(ROT)) * Q[:, 0] + np.sin(r_rad(ROT)) * Q[:, 1]
cam = np.cos(r_rad(TILT)) * nrm + np.sin(r_rad(TILT)) * d
cam /= np.linalg.norm(cam)
ax3.view_init(np.degrees(np.arcsin(cam[2])), np.degrees(np.arctan2(cam[1], cam[0])))

for A, l in zip((ax1, ax2), "ab"):
    A.text(-0.02, 1.03, f"({l})", transform=A.transAxes, ha="right", va="bottom")
ax3.text2D(-0.02, 1.03, "(c)", transform=ax3.transAxes, ha="right", va="bottom")

pp.latexify(fig)
fig.subplots_adjust(left=0.07, right=0.96, bottom=0.16, top=0.87, wspace=0.30)
ax3.set_position([0.65, 0.06, 0.30, 0.81])
save(fig, "fig_circulation", outdir=os.path.join(H, "..", "figures"), png=False)
print("Saved fig_circulation.pdf")
