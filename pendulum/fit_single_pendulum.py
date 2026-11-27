"""Single-pendulum constants of the coupled-pendulum model (Section "A coupled-pendulum benchmark").

Reads only the free-decay record 4_5_Pendulum_Free_Decay.mat (MATLAB v7.3, encoder channel = row 6 of each run,
sampled at 2048 Hz; J. Smith, URI Nonlinear Dynamics Laboratory) and prints
    omega_0 [rad/s]  from the backbone fit  f(A) = f0 * pi / (2 K(sin^2(A/2)))  over half-cycles with 3 < A < 100 deg,
    mu_c [rad], kappa_q  from the least-squares fit of the half-cycle amplitude decrement to the
                         Coulomb + quadratic-drag energy balance over half-cycles with A > 2 deg.
The logic is stage 4 of the lab's reference pipeline (pend_reference/analyze_pendulum.py), unchanged; only the steps
needed for these three constants are kept.  eps_c = 0.02 rad/s in the model is a chosen smoothing constant, not fitted.

Usage:  PEND_RECORD=/path/to/4_5_Pendulum_Free_Decay.mat python fit_single_pendulum.py
The record is not in the git repository (72 MB); it is in the Zenodo record of this archive.
"""
import os, sys
import h5py, numpy as np
from scipy.special import ellipk
from scipy.integrate import quad
from scipy.optimize import least_squares

FS = 2048.0
REC = os.environ.get("PEND_RECORD", "4_5_Pendulum_Free_Decay.mat")
if not os.path.isfile(REC):
    sys.exit(f"record not found: {REC}  (set PEND_RECORD to the path of 4_5_Pendulum_Free_Decay.mat)")

# reference values from the lab pipeline (pend_reference/reference_out/report_numbers.json)
REF = dict(w0=9.894073412099939, mu=0.00934675667231669, kappa=0.004519073377146245)

FD = {}
with h5py.File(REC, "r") as f:
    for k in f["data"].keys():
        FD[k] = f["data"][k][()]


def halfcycles(k):
    """Zero crossings and parabola-refined extrema of the encoder angle (deg) of run k."""
    a = FD[k][6].astype(float); t = np.arange(a.size) / FS
    eq = np.median(a[-int(3 * FS):]); x = a - eq; x0 = x[:int(0.5 * FS)].mean()
    i0 = np.argmax(np.abs(x - x0) > 0.5); ie = len(x) - 1 - np.argmax(np.abs(x[::-1]) > 0.5)
    xs = x[i0:ie + 1]; ts = t[i0:ie + 1]; pos = xs >= 0; ch = np.where(pos[:-1] != pos[1:])[0]
    tz = ts[ch] - (xs[ch] * (ts[ch + 1] - ts[ch]) / (xs[ch + 1] - xs[ch]))
    ext = []; bounds = np.r_[0, ch + 1, len(xs) - 1]
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        seg = xs[b0:b1 + 1]
        if len(seg) < 3:
            continue
        j = np.argmax(np.abs(seg))
        if 0 < j < len(seg) - 1:
            y0, y1, y2 = seg[j - 1], seg[j], seg[j + 1]; den = (y0 - 2 * y1 + y2); d = 0.5 * (y0 - y2) / den if den != 0 else 0
            ext.append(y1 - 0.25 * (y0 - y2) * d)
        else:
            ext.append(seg[j])
    return dict(tz=tz, ext=np.array(ext))


# half-cycle table: amplitude A (deg), frequency f (Hz), amplitude decrement dA (deg)
A_l, f_l, dA_l = [], [], []
for k in FD:
    h = halfcycles(k); ext, tz = h["ext"], h["tz"]
    if len(tz) < 3 or len(ext) < len(tz):
        continue
    Rr = np.abs(np.diff(ext)); n = len(ext)
    for j in range(len(tz) - 1):
        kk = j + 1
        if kk >= n - 1:
            break
        T = tz[j + 1] - tz[j]
        A_l.append((Rr[kk - 1] + Rr[kk]) / 4.0); f_l.append(1 / (2 * T)); dA_l.append((Rr[kk - 1] - Rr[kk]) / 2.0)
A_all, f_all, dA_all = map(np.array, (A_l, f_l, dA_l))

# backbone: ideal pendulum, f0 fitted
def f_ideal(A_deg, f0):
    return f0 * np.pi / (2 * ellipk(np.sin(np.radians(A_deg) / 2) ** 2))

sel = (A_all > 3) & (A_all < 100)
f0 = least_squares(lambda p: f_ideal(A_all[sel], p[0]) - f_all[sel], [1.6]).x[0]; w0 = 2 * np.pi * f0

# loss law: per-half-cycle energy balance, Coulomb (mu) + quadratic drag (kappa)
def I3(Ar):
    return 2 * quad(lambda th: 2 * w0 ** 2 * (np.cos(th) - np.cos(Ar)), 0, Ar, limit=200)[0]

s2 = A_all > 2; Ar = np.radians(A_all[s2]); y = np.radians(dA_all[s2])
X1 = 2 * Ar / np.sin(Ar); X3 = np.array([I3(a) / (w0 ** 2 * np.sin(a)) for a in Ar])
M = np.column_stack([X1, X3]); c = np.linalg.lstsq(M, y, rcond=None)[0]
mu, kappa = c; rms_deg = float(np.degrees(np.sqrt(np.mean((y - M @ c) ** 2))))

print(f"record: {os.path.basename(REC)}  runs: {len(FD)}  half-cycles: {A_all.size}  "
      f"(backbone fit: {int(sel.sum())} with 3<A<100 deg; loss fit: {int(s2.sum())} with A>2 deg)")
print(f"f0      = {f0:.15g} Hz")
print(f"omega_0 = {w0:.15g} rad/s    (paper: 9.894 rad/s)")
print(f"mu_c    = {mu:.15g} rad      (paper: 0.009347 rad)")
print(f"kappa_q = {kappa:.15g}          (paper: 0.004519)")
print(f"loss-fit rms residual = {rms_deg:.6g} deg")
print("relative difference from the lab pipeline (report_numbers.json):")
for name, v in (("omega_0", w0), ("mu_c", mu), ("kappa_q", kappa)):
    ref = REF[{"omega_0": "w0", "mu_c": "mu", "kappa_q": "kappa"}[name]]
    print(f"  {name:8s} {abs(v / ref - 1):.2e}")
