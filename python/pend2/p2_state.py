"""Study 2 (paper 1, coupled pendulum, r = 0.9): state-space SOD of free decays, linear model, non-classical pivots.

Pivot dashpots c1 = 2 zb w0 (1 + d), c2 = 2 zb w0 r^2 (1 - d), d = 0.5. Equal-energy releases with random phases
(project convention), peak LNM-1 angle 15 deg; 30 releases per zb; record until the slower plane has decayed to about
5% (T = 3/(zb w0)); fs = 2048 Hz.
Per plane: product rule (mu_a mu_b)^(1/4)/|s| - 1, largest principal angle to the complex-mode plane (Re v, Im v) in
the scaled state metric (rad, rad/w0), plane-fit damping zeta/zeta_true - 1, and the eigenvalue of the fit on all four
coordinates (subspace fit).
Kinematics: (i) exact; (ii) encoder angles quantized to 0.045 deg, velocity and acceleration by Savitzky--Golay
(61 samples; cubic for the velocity, quintic for the acceleration. The 101-sample cubic acceleration filter of
report NLD-2026-01 attenuates 1.6 Hz by 0.4% and biases |s| by about 2e-3), 0.5 s trimmed at each end;
(iii) as (ii) with symmetric lag-64 covariances (the lagged variant of the noise section).
Writes out_p2.txt and p2.npz."""
import numpy as np, sys, os
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H); sys.path.insert(0, os.path.join(H, '..', '..', 'SOD-toolbox', 'python'))
import sodtoolbox as st
from scipy.linalg import subspace_angles
from scipy.signal import savgol_filter
from model import matrices, complex_modes, state_matrix, equal_energy_ic, W0

OUT = open(os.path.join(H, 'out_p2.txt'), 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); OUT.write(s + '\n'); OUT.flush()

R, D, FS = 0.9, 0.5, 2048.0
QD = np.radians(0.045)
LAG = 64          # samples (31 ms), longer than the derivative filters, far shorter than a period
SC = np.r_[1, 1, 1 / W0, 1 / W0]


def linear_decay(M, K, C, y0, T):
    A = state_matrix(M, K, C)
    t = np.arange(int(T * FS) + 1) / FS
    s, V = np.linalg.eig(A); cc = np.linalg.solve(V, y0)
    E = np.exp(np.outer(t, s))
    Y = ((E * cc) @ V.T).real; Yd = ((E * (cc * s)) @ V.T).real
    return t, Y, Yd


def encoder(Y):
    Xq = QD * np.round(Y[:, :2] / QD)
    V = savgol_filter(Xq, 61, 3, deriv=1, delta=1 / FS, axis=0)
    A = savgol_filter(Xq, 61, 5, deriv=2, delta=1 / FS, axis=0)
    Xs = savgol_filter(Xq, 61, 3, axis=0)
    k = int(0.5 * FS)
    return np.c_[Xs, V][k:-k], np.c_[V, A][k:-k]


def analyse(Y, Yd, wmax=2 * np.pi * 3, lag=0):
    if lag == 0:
        Rs = st.state_sod(Y, Yd)
    else:  # symmetric lagged covariances (white derivative noise removed from both matrices)
        from types import SimpleNamespace
        Sx, Sv = st.covariances(Y, Yd, lag=lag)
        mu, Psi = st.sod_pencil(Sx, Sv, indefinite=True)
        Rs = SimpleNamespace(mu=mu, Psi=Psi, Q=Y @ Psi, Phi=Sx @ Psi)
    planes = st.pair_state(Rs.Q, 1 / FS, wmax, Phi=Rs.Phi)
    Qd = Yd @ Rs.Psi
    out = []
    for a, b, f, c in planes:
        L = st.fit_L(Rs.Q[:, [a, b]], Qd[:, [a, b]])
        s, z = st.plane_eigs(L)
        out.append(dict(prod=(Rs.mu[a] * Rs.mu[b])**0.25, z=z, Phi=Rs.Phi[:, [a, b]]))
    ev = np.linalg.eigvals(st.fit_L(Rs.Q, Qd)); ev = ev[ev.imag > 0]; ev = ev[np.argsort(abs(ev))]
    for o, e in zip(out, ev):
        o['ssub'] = e
    return out


res = {}
for zb in (0.003, 0.01, 0.03):
    T = 3 / (zb * W0)
    M, K, C, _ = matrices(R, (2 * zb * W0 * (1 + D), 2 * zb * W0 * R**2 * (1 - D)))
    s_true, V_true = complex_modes(M, K, C)
    z_true = -s_true.real / np.abs(s_true)
    pr(f'\nzb = {zb}: |s| = {np.round(np.abs(s_true), 4)} rad/s, zeta_true = {np.round(z_true, 5)}, T = {T:.1f} s')
    for kin in ('exact', 'encoder', 'encoder+lag'):
        rng = np.random.default_rng(7)
        rows = []
        for k in range(30):
            y0 = equal_energy_ic(M, K, A1=np.radians(15), rng=rng)
            t, Y, Yd = linear_decay(M, K, C, y0, T)
            if kin != 'exact':
                Y, Yd = encoder(Y)
            out = analyse(Y, Yd, lag=LAG if kin == 'encoder+lag' else 0)
            if len(out) != 2:
                rows.append([np.nan] * 8); continue
            r_ = []
            for i, o in enumerate(out):
                Pt = np.c_[V_true[:, i].real, V_true[:, i].imag] * SC[:, None]
                ang = np.degrees(np.max(subspace_angles(o['Phi'] * SC[:, None], Pt)))
                r_ += [o['prod'] / abs(s_true[i]) - 1, ang, o['z'] / z_true[i] - 1, abs(o['ssub'] / s_true[i] - 1)]
            rows.append(r_)
        rows = np.array(rows); res[(zb, kin)] = rows
        nf = np.isnan(rows[:, 0]).sum()
        med = np.nanmedian(np.abs(rows), 0); mx = np.nanmax(np.abs(rows), 0)
        pr(f'  {kin}: pairing failures {nf}/30')
        for i in range(2):
            pr(f'   plane {i+1}: |prod/|s|-1| med {med[4*i]:.1e} max {mx[4*i]:.1e};  angle med {med[4*i+1]:.2f} max {mx[4*i+1]:.2f} deg;'
               f'  |zeta/zeta-1| med {med[4*i+2]:.1e} max {mx[4*i+2]:.1e};  subspace |s/s-1| max {mx[4*i+3]:.1e}')
    pr(f'  inter-plane correlation scale zb w/dw = {zb * W0 / (abs(s_true[1]) - abs(s_true[0])):.3f}')

np.savez(os.path.join(H, 'p2.npz'), **{f'{k[1]}_{k[0]}': v for k, v in res.items()})
OUT.close()
