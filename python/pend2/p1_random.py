"""Study 1 (paper 1, coupled pendulum, r = 0.9): stationary random excitation, circulation and forcing--damping mismatch.

Linearized model about the hanging equilibrium: M = diag(1, r^2), K = [[w0^2+kc, -kc], [-kc, r w0^2 + kc]],
pivot dashpots c1 = 2 zb w0 (1 + d), c2 = 2 zb w0 r^2 (1 - d); d = 0 gives C = 2 zb w0 M (classical).
Forcing intensities W (<f f^T> = W delta):
  WC   : pivot torque noise proportional to the dashpots, W = C (Wang--Uhlenbeck case)
  base : base-acceleration noise, W = b b^T, b = (1, r)   (the shaker)
  tq1  : torque noise on pendulum 1 only
  iso  : equal independent torques on both pivots, W = I
1a exact covariances (Lyapunov): SOD frequency error per mode, circulation index kappa, residual of the identity
   Sx^-1 Sv = A^T + Sx^-1 S B^T, error after removing S B^T.
1b light-damping law: worst-mode error against zb, slope over zb <= 1e-2.
1c design: base forcing, d = 0.5, zb = 0.01, error and modal forcing ratio against r.
1d data level: nonlinear equations (sin terms), viscous pivots (zb = 0.01, d = 0.5), white base acceleration,
   RMS angle about 3 deg and 15 deg, 1200 s at 2048 Hz (stochastic Heun at 8192 Hz). Encoder angles quantized to
   0.045 deg; velocities by Savitzky--Golay (cubic, 61 samples) and by central difference (h = 8 samples, cd_correct).
   Reports SOD frequencies against the LNM, the measured circulation S12 against the exact linear value, and the
   frequencies after removing the measured S times the known B^T (diagnostic).
Writes out_p1.txt and p1.npz."""
import numpy as np, sys, os
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H); sys.path.insert(0, os.path.join(H, '..', '..', 'SOD-toolbox', 'python'))
from scipy.linalg import eigh, sqrtm
from scipy.signal import savgol_filter
from model import matrices, lnm, stationary_cov, W0
from fast import heun_noise, params

R = 0.9
OUT = open(os.path.join(H, 'out_p1.txt'), 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); OUT.write(s + '\n'); OUT.flush()


def dashpots(zb, d, r=R):
    return (2 * zb * W0 * (1 + d), 2 * zb * W0 * r**2 * (1 - d))


def analyse(Sx, Sv, Sk, M, K, C):
    w, _ = lnm(M, K)
    mu = eigh(Sv, Sx, eigvals_only=True)
    err = np.sqrt(mu) / w - 1
    B = np.linalg.solve(M, C); A = np.linalg.solve(M, K)
    Ac = np.linalg.solve(Sx, Sv - Sk @ B.T)
    errc = np.sqrt(np.sort(np.linalg.eigvals(Ac).real)) / w - 1
    ires = np.linalg.norm(np.linalg.solve(Sx, Sv) - A.T - np.linalg.solve(Sx, Sk @ B.T)) / np.linalg.norm(A)
    Sxi = np.linalg.inv(sqrtm(Sx).real); Svi = np.linalg.inv(sqrtm(Sv).real)
    kap = np.linalg.norm(Sxi @ Sk @ Svi, 2)
    return err, errc, ires, kap


def case(zb, d, kind, r=R):
    M, K, C, b = matrices(r, dashpots(zb, d, r))
    W = {'WC': C, 'base': np.outer(b, b), 'tq1': np.diag([1.0, 0.0]), 'iso': np.eye(2)}[kind]
    S = stationary_cov(M, K, C, W)
    Sx, Sv, Sxv = S[:2, :2], S[2:, 2:], S[:2, 2:]
    Sk = (Sxv - Sxv.T) / 2
    w, P = lnm(M, K)
    F = P.T @ W @ P
    rho = F[0, 1] / np.sqrt(F[0, 0] * F[1, 1]) if F[1, 1] > 0 else np.nan
    return analyse(Sx, Sv, Sk, M, K, C) + (rho, F[1, 1] / F[0, 0])


M0, K0, _, _ = matrices(R)
w0s, P0 = lnm(M0, K0)
pr(f'Coupled pendulum r = {R}, w0 = {W0} rad/s, LNM frequencies (Hz): {np.round(w0s / 2 / np.pi, 5)}')
pr('LNM shapes (columns, max-normalized):', np.round(P0 / np.abs(P0).max(0), 4).tolist())

pr('\n[1a] Exact covariances, zb = 0.01')
pr(f'{"case":6s} {"d":>5s} {"err1":>11s} {"err2":>11s} {"kappa":>9s} {"|err| -SB^T":>12s} {"identity":>9s} {"rho_F":>7s} {"F22/F11":>8s}')
tab = {}
for kind in ('WC', 'base', 'tq1', 'iso'):
    for d in (0.0, 0.5, 0.9):
        err, errc, ires, kap, rho, fr = case(0.01, d, kind)
        tab[(kind, d)] = (err, errc, ires, kap)
        pr(f'{kind:6s} {d:5.2f} {err[0]:11.3e} {err[1]:11.3e} {kap:9.2e} {np.abs(errc).max():12.1e} {ires:9.1e} {rho:7.3f} {fr:8.3g}')

pr('\n[1b] Light-damping law: worst-mode |error| against zb')
zbs = np.logspace(-4, -0.5, 15)
law = {}
for kind in ('base', 'tq1', 'iso'):
    for d in (0.0, 0.5):
        e = np.array([np.abs(case(z, d, kind)[0]).max() for z in zbs])
        m = zbs <= 1e-2
        sl = np.polyfit(np.log(zbs[m]), np.log(e[m]), 1)[0]
        law[(kind, d)] = e
        pr(f'{kind:5s} d={d:.1f}: slope (zb <= 1e-2) {sl:5.2f};  |err| at zb = 1e-3, 1e-2, 1e-1: '
           f'{np.interp(-3, np.log10(zbs), e):.2e} {np.interp(-2, np.log10(zbs), e):.2e} {np.interp(-1, np.log10(zbs), e):.2e}')

pr('\n[1c] Design: base forcing, zb = 0.01, d = 0.5, against length ratio r')
rs = np.array([1.0, 0.98, 0.95, 0.9, 0.85, 0.8, 0.75])
des = []
for r in rs:
    err, errc, ires, kap, rho, fr = case(0.01, 0.5, 'base', r)
    M, K, _, _ = matrices(r); w, _ = lnm(M, K)
    des.append([r, *(w / 2 / np.pi), *err, kap, fr])
    pr(f'r={r:.2f}: f = {w[0]/2/np.pi:.4f}, {w[1]/2/np.pi:.4f} Hz;  err = {err[0]:+.2e}, {err[1]:+.2e};  kappa = {kap:.3f};  F22/F11 = {fr:.3g}')
des = np.array(des)

pr('\n[1d] Data level: nonlinear model, white base acceleration, quantized encoders (20 realizations, seeds 0..19)')
FS, UP = 2048.0, 4
dt = 1 / (FS * UP)
QD = np.radians(0.045)
zb, d = 0.01, 0.5
c = dashpots(zb, d)
P = params(R, c=c)
M, K, C, b = matrices(R, c)
l1 = P[8]
Slin = stationary_cov(M, K, C, np.outer(b, b) / l1**2)       # per unit base-acceleration intensity
w, _ = lnm(M, K)
Bmat = np.linalg.solve(M, C)
N_SEEDS = 20
T = 1200.0
nsteps = int(T / dt)
ndrop = int(60 * FS)
h = 8
from scipy.optimize import brentq


def _iqr_str(arr):
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    return f'{q50:+.3e} [{q25:+.3e}, {q75:+.3e}] (IQR {q75 - q25:.2e})'


data = {}
table5_stats = {}
for rms_deg in (3.0, 15.0):
    qa = (np.radians(rms_deg) / np.sqrt(Slin[0, 0]))**2
    Sk_ex = (Slin[:2, 2:] - Slin[:2, 2:].T)[0, 1] / 2 * qa
    labs = ('exact', 'SG', 'cd8')
    # Per seed: e[2], s12, ec[2], rms_deg[2]
    all_e = {lab: [] for lab in labs}
    all_s12 = {lab: [] for lab in labs}
    all_ec = {lab: [] for lab in labs}
    all_rms = []
    for seed in range(N_SEEDS):
        Y = heun_noise(np.zeros(4), P, qa, np.zeros((2, 2)), dt, nsteps, UP, seed)[ndrop:]
        X, V = Y[:, :2], Y[:, 2:]
        Xq = QD * np.round(X / QD)
        Vsg = savgol_filter(Xq, 61, 3, deriv=1, delta=1 / FS, axis=0)
        Vcd = (Xq[2 * h:] - Xq[:-2 * h]) / (2 * h / FS)
        for lab, XX, VV in (('exact', X, V), ('SG', Xq, Vsg), ('cd8', Xq[h:-h], Vcd)):
            XXc = XX - XX.mean(0)
            VVc = VV - VV.mean(0)
            Sx = XXc.T @ XXc / len(XXc)
            Sv = VVc.T @ VVc / len(VVc)
            Sxv = XXc.T @ VVc / len(XXc)
            Sk = (Sxv - Sxv.T) / 2
            mu = eigh(Sv, Sx, eigvals_only=True)
            fq = np.sqrt(mu)
            if lab == 'cd8':  # central-difference gain sin(w h dt)/(w h dt) on each SOD frequency
                g = lambda x: np.sin(x * h / FS) / (x * h / FS)
                fq = np.array([brentq(lambda x: x * g(x) - f0, 0.5 * f0, 2 * f0) for f0 in fq])
            Ac = np.linalg.solve(Sx, Sv - Sk @ Bmat.T)
            fc = np.sqrt(np.sort(np.linalg.eigvals(Ac).real))
            all_e[lab].append(fq / w - 1)
            all_s12[lab].append(Sk[0, 1])
            all_ec[lab].append(fc / w - 1)
            if lab == 'exact':
                all_rms.append(np.degrees(np.sqrt(np.diag(Sx))))
    all_rms = np.array(all_rms)
    pr(f'RMS target {rms_deg} deg (measured median {np.median(all_rms, 0).round(2)} deg):  exact linear S12 = {Sk_ex:.4e}')
    res = {}
    for lab in labs:
        e_arr = np.array(all_e[lab])
        s12_arr = np.array(all_s12[lab])
        ec_arr = np.array(all_ec[lab])
        res[lab] = (e_arr, s12_arr, ec_arr)
        pr(f'   {lab:6s} m1 SOD   : {_iqr_str(e_arr[:, 0])}')
        pr(f'   {lab:6s} m2 SOD   : {_iqr_str(e_arr[:, 1])}')
        pr(f'   {lab:6s} S12      : {_iqr_str(s12_arr)}')
        pr(f'   {lab:6s} m1 -SB^T : {_iqr_str(ec_arr[:, 0])}')
        pr(f'   {lab:6s} m2 -SB^T : {_iqr_str(ec_arr[:, 1])}')
    data[rms_deg] = res
    table5_stats[f'rms{int(rms_deg)}_exact_e'] = np.array(all_e['exact'])
    table5_stats[f'rms{int(rms_deg)}_SG_e'] = np.array(all_e['SG'])
    table5_stats[f'rms{int(rms_deg)}_cd8_e'] = np.array(all_e['cd8'])
    table5_stats[f'rms{int(rms_deg)}_exact_ec'] = np.array(all_ec['exact'])
    table5_stats[f'rms{int(rms_deg)}_SG_ec'] = np.array(all_ec['SG'])
    table5_stats[f'rms{int(rms_deg)}_cd8_ec'] = np.array(all_ec['cd8'])
    table5_stats[f'rms{int(rms_deg)}_S12'] = np.vstack([all_s12['exact'], all_s12['SG'], all_s12['cd8']])

np.savez(os.path.join(H, 'p1.npz'), zbs=zbs, law_keys=np.array([f'{k[0]}_{k[1]}' for k in law]),
         law=np.array(list(law.values())), design=des, w=w0s, **table5_stats)
OUT.close()
