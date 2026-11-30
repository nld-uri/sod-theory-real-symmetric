"""Study 3 (paper 1, coupled pendulum, r = 0.9): windowed SOD along nonlinear free decays released on an NNM.

Releases from rest on NNM1 or NNM2 of the conservative pair at a1 = 90 deg (shooting, nnm.py). Losses: Coulomb plus
quadratic drag of the 1-DOF fit (report NLD-2026-01) on both pivots, scaled by each pendulum's inertia (loss2 = 1);
variant 'uneq' doubles the losses of pendulum 2 (loss2 = 2), which pushes the decay off the NNM.
Integration: RK4 at 8192 Hz, output 2048 Hz, 60 s.
Windows: 4 linear periods of the mode, step 1/2 window. Per window:
  rank-1 configuration SOD frequency (leading POD direction of the window), plain and with the symmetric boundary
  correction (Sigma_v - sym[x v^T]_0^T / T);
  2x2 state SOD on (q, qdot) of the same direction: geometric mean of the pair, (mu_a mu_b)^(1/4);
references from the NNM backbone over the window: omega(a_k) at the half-cycle extrema a_k of pendulum 1, averaged as
sqrt(sum omega^2 a_k^2 / sum a_k^2) (SOD weights each half cycle by its mean square); the same average of the orbit
mean-square frequency msf; and the zero-crossing frequency of the window. Window amplitude: RMS of the a_k; also the equivalent peak amplitude A*, at which the backbone frequency
equals the weighted reference (used to plot windows on the backbone). Windows with RMS amplitude below 5 deg are
excluded from the statistics: there Coulomb friction stops the motion within a window.
Kinematics: exact, and encoder (0.045 deg quantization; SG cubic 61-sample velocity; SG quintic 61-sample acceleration).
Writes out_p3.txt and p3.npz."""
import numpy as np, sys, os
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
from scipy.signal import savgol_filter
from scipy.linalg import eigh
from model import MU_C, KAP_Q, W0, matrices, lnm
from fast import rk4_sine, params
from nnm import backbone

OUT = open(os.path.join(H, 'out_p3.txt'), 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); OUT.write(s + '\n'); OUT.flush()

R, FS, UP, TREC = 0.9, 2048.0, 4, 60.0
QD = np.radians(0.045)
M, K, _, _ = matrices(R); wl, _ = lnm(M, K)

BB = {m: backbone(R, m, amax_deg=92.0, n=92) for m in (1, 2)}
for m in (1, 2):
    b = BB[m]
    pr(f'NNM{m} backbone (r = {R}): f(1 deg) = {b["omega"][0]/2/np.pi:.5f} Hz, f(90 deg) = '
       f'{np.interp(np.radians(90), b["a1"], b["omega"])/2/np.pi:.5f} Hz; msf/omega - 1 at 30, 60, 90 deg: '
       + ', '.join(f'{np.interp(np.radians(a), b["a1"], b["msf"] / b["omega"]) - 1:.2e}' for a in (30, 60, 90)))


def win_stats(X, V, A, i0, n, boundary):
    x, v = X[i0:i0 + n], V[i0:i0 + n]
    lam, U = np.linalg.eigh(x.T @ x)
    u = U[:, -1]
    q, qd, qdd = x @ u, v @ u, A[i0:i0 + n] @ u
    T = (n - 1) / FS
    sv = np.mean(qd**2)
    if boundary:
        sv -= (q[-1] * qd[-1] - q[0] * qd[0]) / T
    f_cfg = np.sqrt(sv / np.mean(q**2))
    Y, Yd = np.c_[q, qd], np.c_[qd, qdd]
    Sx, Sv = Y.T @ Y / n, Yd.T @ Yd / n
    if boundary:
        Bm = (np.outer(Y[-1], Yd[-1]) - np.outer(Y[0], Yd[0])) / T
        Sv = Sv - (Bm + Bm.T) / 2
    mu = eigh(Sv, Sx, eigvals_only=True)
    f_st = (np.prod(np.maximum(mu, 0)))**0.25
    # half-cycle extrema of the window coordinate on pendulum 1 (amplitudes a_k) and linearly interpolated zero-crossing frequency
    th = X[i0:i0 + n, 0]
    pos = th >= 0
    ch = np.where(pos[:-1] != pos[1:])[0]
    pk = np.array([np.max(np.abs(th[a:b + 1])) for a, b in zip(ch[:-1], ch[1:])])
    if len(ch) > 2:
        tz = (ch - th[ch] / (th[ch + 1] - th[ch])) / FS
        f_zc = np.pi / np.mean(np.diff(tz))
    else:
        f_zc = np.nan
    return f_cfg, f_st, pk, f_zc


def encoder(Y):
    Xq = QD * np.round(Y[:, :2] / QD)
    return (savgol_filter(Xq, 61, 3, axis=0), savgol_filter(Xq, 61, 3, deriv=1, delta=1 / FS, axis=0),
            savgol_filter(Xq, 61, 5, deriv=2, delta=1 / FS, axis=0))


res = {}
for m in (1, 2):
    b = BB[m]
    a1 = np.radians(90.0); a2 = np.interp(a1, b['a1'], b['a2'])
    for lab, loss2 in (('eq', 1.0), ('uneq', 2.0)):
        P = params(R, mu=MU_C, kap=KAP_Q, loss2=loss2)
        Y = rk4_sine(np.r_[a1, a2, 0, 0], P, 0.0, 1.0, 1 / (FS * UP), int(TREC * FS * UP), UP)
        from fast import _acc
        Acc = np.array([_acc(*y, 0.0, P) for y in Y])
        n = int(round(4 * 2 * np.pi / wl[m - 1] * FS)); step = n // 2
        kinds = {'exact': (Y[:, :2], Y[:, 2:], Acc)}
        kinds['encoder'] = encoder(Y)
        for kin, (X, V, A) in kinds.items():
            rows = []
            for i0 in range(int(0.5 * FS), len(X) - n - int(0.5 * FS), step):
                if np.min(np.abs(X[i0:i0 + n, 0]).reshape(4, -1).max(1) if n % 4 == 0 else [np.max(np.abs(X[i0:i0 + n, 0]))]) < np.radians(2):
                    break
                fc0, fs0, pk, fzc = win_stats(X, V, A, i0, n, False)
                fc1, fs1, _, _ = win_stats(X, V, A, i0, n, True)
                # amplitude-weighted backbone reference: SOD averages omega^2 with weight a^2 over the window
                wk = np.interp(pk, b['a1'], b['omega']); mk = np.interp(pk, b['a1'], b['msf'])
                om = np.sqrt(np.sum(wk**2 * pk**2) / np.sum(pk**2)); ms = np.sqrt(np.sum(mk**2 * pk**2) / np.sum(pk**2))
                amp = np.sqrt(np.mean(pk**2))
                # equivalent peak amplitude: the backbone amplitude whose frequency equals the weighted reference
                bo = b['omega']; Astar = np.interp(-om, -bo, b['a1']) if m else 0  # backbone softens: omega decreasing in a1
                rows.append([np.degrees(amp), fc0 / om - 1, fc1 / om - 1, fs0 / om - 1, fs1 / om - 1, ms / om - 1, fzc / om - 1,
                             om, np.degrees(Astar)])
            rows = np.array(rows); res[(m, lab, kin)] = rows
            sel = rows[:, 0] >= 5
            mfun = lambda c: (np.nanmedian(rows[sel, c]), np.nanmax(np.abs(rows[sel, c])))
            pr(f'NNM{m} {lab:4s} {kin:7s}: {sel.sum():2d} windows (A >= 5 deg), A from {rows[0,0]:.1f} deg;  '
               f'cfg plain {mfun(1)[0]:+.1e} (max {mfun(1)[1]:.1e}), cfg corr {mfun(2)[0]:+.1e} (max {mfun(2)[1]:.1e}), '
               f'state plain {mfun(3)[0]:+.1e} (max {mfun(3)[1]:.1e}), state corr {mfun(4)[0]:+.1e} (max {mfun(4)[1]:.1e}); '
               f'msf/omega-1 median {np.median(rows[sel,5]):+.1e}; zero-crossing/omega-1 {mfun(6)[0]:+.1e} (max {mfun(6)[1]:.1e})')
            if (~sel).any():
                pr(f'      excluded windows (A < 5 deg): {(~sel).sum()}, amplitudes {np.round(rows[~sel,0],1)} deg, '
                   f'corrected cfg errors {np.round(rows[~sel,2],4)}, plain {np.round(rows[~sel,1],4)}')

np.savez(os.path.join(H, 'p3.npz'), **{f'nnm{k[0]}_{k[1]}_{k[2]}': v for k, v in res.items()},
         **{f'bb{m}_{key}': BB[m][key] for m in (1, 2) for key in ('a1', 'a2', 'omega', 'msf', 'E')})
OUT.close()
