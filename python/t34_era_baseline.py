"""Baseline for the noise study: eigensystem realization algorithm (ERA) on the same free-decay records as
figdata_noise.py (Table 3 / Fig. 7), plus covariance-driven SSI on exact output correlations for the
Farooq--Feeny mismatch case.

A. Records: 3-DOF chain (common.py), Rayleigh zeta = 0.01, windows of 3 T1, 30 equal-energy initial states, white
   noise at a fraction of each channel's window RMS; 60 and 150 samples per shortest period. The random stream
   reproduces figdata_noise.py exactly (same seed and draw order), so SOD-cd is recomputed as a check against
   Table 3.
   ERA on the displacement free response (three outputs): block Hankel matrices H0, H1 with p block rows and
   q = N - p - 1 columns, p = floor(N/3); SVD of H0 truncated at the true order 2n = 6 (no order selection);
   A = S^-1/2 U^T H1 V S^-1/2; poles s = ln(z)/dt; for Rayleigh damping |s_i| = omega_i, so the error is
   max_i | |s_i| / omega_i - 1 |, poles matched by sorting |s| (upper half plane).
   The true order favours ERA: in practice the order must be chosen, e.g. from a stabilization diagram.
B. Covariance-driven SSI on exact output correlations R_k = C_d A_d^k G (Lyapunov), 8-DOF chain of Farooq and
   Feeny, C = cM, white noise at mass 1, zeta_1 = 0.8 (where SOD errs by 9%). SSI identifies the state matrix
   from R_k whatever the forcing intensity W, so it carries no mismatch bias.
Writes out_t34.txt and t34.npz."""
import numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.linalg import eigh, expm, solve_continuous_lyapunov as lyap, svd
from t9_noise_sampling import ests, trajectory, C, w, n, T1
from common import ee_state

OUT = open('out_t34.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()


def era(y, dt, order, p=None):
    N, m = y.shape
    p = p or N // 3
    q = N - p - 1
    H0 = np.empty((p * m, q)); H1 = np.empty((p * m, q))
    for i in range(p):
        H0[i * m:(i + 1) * m] = y[i:i + q].T
        H1[i * m:(i + 1) * m] = y[i + 1:i + 1 + q].T
    U, S, Vt = svd(H0, full_matrices=False)
    U, S, Vt = U[:, :order], S[:order], Vt[:order]
    Si = np.diag(S**-0.5)
    A = Si @ U.T @ H1 @ Vt.T @ Si
    s = np.log(np.linalg.eigvals(A).astype(complex)) / dt
    s = s[s.imag > 0]
    return s


def era_err(xn, dt):
    s = era(xn, dt, 2 * n)
    if len(s) != n:
        e6 = np.nan
    else:
        e6 = np.max(np.abs(np.sort(np.abs(s)) / w - 1))
    return e6


# ---------------- A: same records as figdata_noise.py
rng = np.random.default_rng(11)
lev = np.r_[0, np.geomspace(1e-4, 1e-1, 10)]
rows = []
pr('A. ERA on the noise-study records (median worst-mode error over 30 initial states; SOD-cd recomputed as a check)')
pr(f'{"spp":>4s} {"noise":>8s} {"SOD-cd":>9s} {"lag":>9s} {"ERA(6)":>9s} {"ERA fail":>9s}')
for spp in [60, 150]:
    dt = (2 * np.pi / w[-1]) / spp
    for nl in lev:
        E = []
        for r in range(30):
            z0 = ee_state(rng); t = np.arange(0, 3 * T1, dt); x, _, _ = trajectory(C, z0, t)
            xn = x + nl * x.std(0) * rng.standard_normal(x.shape)
            e = ests(xn, t, dt)
            e6 = era_err(xn, dt)
            E.append([np.max(abs(e['SOD-cd'] / w - 1)), np.max(abs(e['SOD-lag'] / w - 1)), e6])
        E = np.array(E)
        row = [spp, nl, *np.nanmedian(E, 0), np.isnan(E[:, 2]).mean()]
        rows.append(row)
        pr(f'{spp:4d} {nl:8.1e} {row[2]:9.2e} {row[3]:9.2e} {row[4]:9.2e} {row[5]:9.2f}')
rows = np.array(rows)

# ---------------- B: covariance-driven SSI on exact correlations, Farooq--Feeny case
nF = 8; M = np.diag([2.] + [1.] * 7)
K = 2 * np.eye(nF) - np.eye(nF, k=1) - np.eye(nF, k=-1); K[-1, -1] = 1.0
w2, _ = eigh(K, M); wF = np.sqrt(w2); Mi = np.linalg.inv(M)
pr('\nB. Covariance-driven SSI on exact output correlations (8-DOF chain, C = cM, white noise at mass 1)')
for z1 in (0.027, 0.8):
    c = 2 * z1 * wF[0]
    Ac = np.block([[np.zeros((nF, nF)), np.eye(nF)], [-Mi @ K, -c * np.eye(nF)]])
    G = np.vstack([np.zeros((nF, nF)), Mi]); W = np.zeros((nF, nF)); W[0, 0] = 1.0
    P = lyap(Ac, -G @ W @ G.T)
    dt = 0.5; Ad = expm(Ac * dt); Cd = np.hstack([np.eye(nF), np.zeros((nF, nF))])
    Gd = Ad @ P @ Cd.T                                 # E[z_{k+1} x_k^T]
    R = [Cd @ np.linalg.matrix_power(Ad, k - 1) @ Gd for k in range(1, 2 * 40 + 2)]   # R_k = E[x_{k} x_0^T], k>=1
    p = 40
    H0 = np.block([[R[i + j] for j in range(p)] for i in range(p)])
    H1 = np.block([[R[i + j + 1] for j in range(p)] for i in range(p)])
    U, S, Vt = svd(H0); o = 2 * nF
    U, S, Vt = U[:, :o], S[:o], Vt[:o]; Si = np.diag(S**-0.5)
    Aid = Si @ U.T @ H1 @ Vt.T @ Si
    s = np.log(np.linalg.eigvals(Aid).astype(complex)) / dt; s = s[s.imag > 0]
    s_true = np.linalg.eigvals(Ac); s_true = s_true[s_true.imag > 0]
    err = np.max(np.abs(np.sort(np.abs(s)) / np.sort(np.abs(s_true)) - 1))
    # SOD on the same exact covariances (Sigma_x, Sigma_v)
    Sx, Sv = P[:nF, :nF], P[nF:, nF:]
    wS = np.sqrt(np.sort(eigh(Sv, Sx, eigvals_only=True)))
    pr(f'zeta_1 = {z1}: SSI-COV worst |s| error {err:.1e};  SOD worst omega error {np.max(np.abs(wS / wF - 1)):.2e}')
np.savez('t34.npz', A=rows)
OUT.close()
