"""Study 4 (coupled pendulum, r = 0.9): stepped-sine base excitation, up and down sweeps, as on the 1-DOF rig.

Model: nonlinear equations, Coulomb plus quadratic losses of the 1-DOF fit (report NLD-2026-01) on both pivots
(loss2 = 1), no viscous term. Base displacement X0 sin(2 pi fd t), X0 = 3, 4, 5, 6 mm. Drive frequency 1.00 to 2.20 Hz
in 0.01 Hz steps, up and down; each step continues from the end state of the previous one with a continuous base phase. Dwell 40 s per step; the
last 10 s are analysed (RK4 at 4096 Hz, output 2048 Hz). Steady-state check: first-harmonic amplitude change between
the last two 5 s blocks.
Per step: first-harmonic amplitude and phase of each angle relative to the base displacement (least squares at fd),
and the 2x2 configuration SOD of the 10 s record (exact kinematics): its two frequencies relative to the drive,
sqrt(mu_i)/(2 pi fd) - 1. For a single-harmonic orbit Sigma_v = omega_d^2 Sigma_x, so both SOD frequencies equal the
drive frequency and the pencil carries no modal information; harmonics alone split them.
Data for the forced-response paper: saved per step (harmonic amplitudes, phases, SOD frequencies, check) to p4.npz.
Writes out_p4.txt."""
import numpy as np, sys, os, time
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from scipy.linalg import eigh
from model import MU_C, KAP_Q
from fast import rk4_sine, params

OUT = open(os.path.join(H, 'out_p4.txt'), 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); OUT.write(s + '\n'); OUT.flush()

R, FS, UP, DWELL, KEEP = 0.9, 2048.0, 2, 40.0, 10.0
P = params(R, mu=MU_C, kap=KAP_Q)
freqs = np.round(np.arange(1.00, 2.2001, 0.01), 2)


def step(y0, X0, fd, phase):
    # base phase continuous across steps: start this step at t0 with 2 pi fd t0 = phase
    t0 = phase / (2 * np.pi * fd)
    Y = rk4_sine(y0, P, X0, fd, 1 / (FS * UP), int(DWELL * FS * UP), UP, t0)
    return Y, (phase + 2 * np.pi * fd * DWELL) % (2 * np.pi), t0


def analyse(Y, fd, t0):
    n = int(KEEP * FS)
    Z = Y[-n:]
    t = t0 + (np.arange(len(Y)) / FS)[-n:]
    Bm = np.c_[np.sin(2 * np.pi * fd * t), np.cos(2 * np.pi * fd * t)]
    c = np.linalg.lstsq(Bm, Z[:, :2], rcond=None)[0]           # th_i ~ c0 sin + c1 cos
    amp = np.hypot(c[0], c[1]); ph = np.arctan2(c[1], c[0])     # phase relative to the base displacement sine
    h = n // 2
    c1 = np.linalg.lstsq(Bm[:h], Z[:h, 0], rcond=None)[0]; c2 = np.linalg.lstsq(Bm[h:], Z[h:, 0], rcond=None)[0]
    chk = np.hypot(*c2) / max(np.hypot(*c1), 1e-12) - 1
    X, V = Z[:, :2] - Z[:, :2].mean(0), Z[:, 2:] - Z[:, 2:].mean(0)
    Sx, Sv = X.T @ X / n, V.T @ V / n
    if np.linalg.cond(Sx) > 1e12:
        sodf = np.array([np.nan, np.nan])
    else:
        sodf = np.sqrt(np.maximum(eigh(Sv, Sx, eigvals_only=True), 0)) / (2 * np.pi * fd) - 1
    # harmonic content of pendulum 1: RMS beyond the first harmonic over the first-harmonic RMS
    res = Z[:, 0] - Bm @ c[:, 0]
    hc = np.std(res - res.mean()) / (amp[0] / np.sqrt(2) + 1e-15)
    return amp, ph, sodf, chk, hc


out = {}
tclock = time.time()
for X0mm in (3, 4, 5, 6):
    for direction in ('up', 'down'):
        fs_ = freqs if direction == 'up' else freqs[::-1]
        y = np.zeros(4); phase = 0.0
        rows = []
        for fd in fs_:
            Y, phase_next, t0 = step(y, X0mm * 1e-3, fd, phase)
            y = Y[-1].copy()
            amp, ph, sodf, chk, hc = analyse(Y, fd, t0)
            phase = phase_next
            rows.append([fd, *np.degrees(amp), *np.degrees(ph), *sodf, chk, hc])
        rows = np.array(rows)
        out[(X0mm, direction)] = rows
        i = np.argmax(rows[:, 1])
        pr(f'{X0mm} mm {direction:4s}: peak th1 = {rows[i,1]:6.2f} deg at {rows[i,0]:.2f} Hz (th2 {rows[i,2]:.2f} deg); '
           f'max |steady-state check| {np.nanmax(np.abs(rows[:,7])):.1e}; '
           f'SOD/fd - 1 (median |.|, max |.|) {np.nanmedian(np.abs(rows[:,5:7])):.1e}, {np.nanmax(np.abs(rows[:,5:7])):.1e}; '
           f'max harmonic content {np.nanmax(rows[:,8]):.3f};  elapsed {time.time()-tclock:.0f} s')

# hysteresis: frequencies where up and down sweeps differ by more than 2 deg in th1
for X0mm in (3, 4, 5, 6):
    u = out[(X0mm, 'up')]; dn = out[(X0mm, 'down')][::-1]
    diff = np.abs(u[:, 1] - dn[:, 1]) > 2.0
    if diff.any():
        fr = u[diff, 0]
        pr(f'{X0mm} mm: up/down differ (> 2 deg in th1) on {fr.min():.2f}-{fr.max():.2f} Hz ({diff.sum()} steps)')
    else:
        pr(f'{X0mm} mm: no hysteresis band above 2 deg')
allrows = np.vstack(list(out.values()))
st_ = np.abs(allrows[:, 7]) < 0.01      # steady step: first-harmonic amplitude of th1 changes < 1% between 5 s blocks
pr(f'steady steps (|check| < 0.01): {st_.sum()} of {len(allrows)}; smoothest SOD frequency / drive - 1: '
   f'median |.| {np.median(np.abs(allrows[st_, 5])):.2e}, max |.| {np.max(np.abs(allrows[st_, 5])):.2e}; '
   f'second direction median |.| {np.median(np.abs(allrows[st_, 6])):.2e}')
pr('columns: fd, amp1, amp2 (deg), phase1, phase2 (deg, re base displacement), SOD1/fd-1, SOD2/fd-1, check, harmonic content')
np.savez(os.path.join(H, 'p4.npz'), **{f'X{k[0]}mm_{k[1]}': v for k, v in out.items()})
OUT.close()
