"""Baseline M7(b): covariance-driven stochastic subspace identification (SSI-COV) on finite random-response records,
beside SOD on the same records. Two forcing--damping mismatch cases of the paper.

SSI-COV (Peeters & De Roeck 1999), displacement outputs only:
  R_k = (1/(N-k)) sum_j y_{j+k} y_j^T, k = 1..2p;  block Toeplitz H0 = [R_{i+j+1}], H1 = [R_{i+j+2}], i,j = 0..p-1;
  SVD of H0 truncated at order o; A_d = S^-1/2 U^T H1 V S^-1/2; poles s = ln(z)/dt, upper half plane.
  Model order: (i) true order 2n; (ii) stabilization rule: orders 2n..2n+20 step 2 (pendulum) or 16..60 step 4
  (8-DOF chain); a pole of the highest order is kept if each of the four next-lower orders has a pole within 2% in
  |s| and within max(20% zeta, 0.005) in zeta, and 0 < zeta < 1. For evaluation only, true and estimated poles are
  matched one to one (Hungarian algorithm) on the cost | |s^|/|s|-1 | + |zeta^-zeta| (accepted if <= 0.2); an
  unmatched true pole counts as missed. Seeds: default_rng([seed, L, 1000 zeta_1]), independent across rows.
  Failure control: white sensor noise in R_0 must leave the correct build exact and break a build that uses R_0.
  Error: max_i | |s_hat_i| / |s_i| - 1 |.
SOD on the same records uses the exact simulated velocity (best case for SOD); its target is omega_i.

A. Farooq--Feeny 8-DOF chain (M = diag(2,1,...,1), unit springs, fixed at one end, C = cM, white force at mass 1),
   zeta_1 = 0.027 and 0.8. Exact discrete-time simulation of the state (z_{k+1} = A_d z_k + w_k, Q_d = P - A_d P A_d^T,
   stationary start), dt = 0.5, p = 100 block rows. Records of 100, 1000 and 10000 T1; 20 seeds; displacement noise 0 and 1% of channel RMS.
   C = cM gives |s_i| = omega_i, so SSI and SOD share the target.
B. Coupled pendulum, r = 0.9, viscous pivots zeta_b = 0.01, d = 0.5, white base acceleration: the records of
   pend2/p1_random.py [1d] (same generator, same seed 7, 1200 s minus 60 s, 3 and 15 deg RMS), exact angles and
   0.045 deg encoder angles. Decimated 2048 -> 25.6 Hz (scipy decimate, FIR, zero phase, factors 8 and 10).
   SSI target: poles of the linearized model; SOD target: LNM frequencies (omega_i and |s_i| differ by < 1e-4 here).
   Also SSI-COV on exact output correlations of the linear model (no finite-record or sensor error).
Writes out_t35.txt and t35.npz."""
import numpy as np, sys, os, time, warnings
warnings.filterwarnings("ignore")
from scipy.linalg import eigh, expm, solve_continuous_lyapunov as lyap, svd, cholesky
from scipy.signal import decimate, savgol_filter
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(H, 'pend2'))

OUT = open(os.path.join(H, 'out_t35.txt'), 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()


def corr(y, kmax):
    y = y - y.mean(0); N = len(y)
    return [y[k:].T @ y[:N - k] / (N - k) for k in range(kmax + 1)]


def ssi_poles(R, p, orders, dt):
    m = R[0].shape[0]
    H0 = np.block([[R[i + j + 1] for j in range(p)] for i in range(p)])
    H1 = np.block([[R[i + j + 2] for j in range(p)] for i in range(p)])
    U, S, Vt = svd(H0)
    out = {}
    for o in orders:
        Si = np.diag(S[:o]**-0.5)
        A = Si @ U[:, :o].T @ H1 @ Vt[:o].T @ Si
        s = np.log(np.linalg.eigvals(A).astype(complex)) / dt
        out[o] = s[s.imag > 0]
    return out


def zeta(s): return -s.real / np.abs(s)


def stabilized(P, orders, nchk=4, ftol=0.02, ztol=0.2):
    """Poles of the highest order that recur in each of the nchk next-lower orders within ftol in |s| and
    max(ztol*zeta, 0.005) in zeta, with 0 < zeta < 1. Uses no knowledge of the true poles."""
    top = P[orders[-1]]
    keep = []
    for s in top:
        z = zeta(s)
        if not (0 < z < 1): continue
        ok = True
        for o in orders[-1 - nchk:-1]:
            c = P[o]
            if len(c) == 0: ok = False; break
            d = np.abs(np.abs(c) / abs(s) - 1) + np.abs(zeta(c) - z)
            j = np.argmin(d)
            if abs(abs(c[j]) / abs(s) - 1) > ftol or abs(zeta(c[j]) - z) > max(ztol * z, 0.005): ok = False; break
        if ok: keep.append(s)
    return np.array(keep)


def assign(est, true, tol=0.2):
    """Evaluation only: one-to-one matching of estimated to true poles (Hungarian algorithm) on the cost
    | |s^|/|s|-1 | + |zeta^ - zeta|. Returns signed relative |s| errors per true pole (nan if unmatched or cost > tol)
    and the number of estimates left unmatched."""
    from scipy.optimize import linear_sum_assignment
    e = np.full(len(true), np.nan)
    if len(est) == 0: return e, 0
    D = np.array([[abs(abs(a) / abs(t) - 1) + abs(zeta(a) - zeta(t)) for a in est] for t in true])
    r, c = linear_sum_assignment(D)
    ok = 0
    for i, j in zip(r, c):
        if D[i, j] <= tol: e[i] = abs(est[j]) / abs(true[i]) - 1; ok += 1
    return e, len(est) - ok


def match_err(est, true, tol=0.2):
    e, nsp = assign(est, true, tol)
    return (np.max(np.abs(e)) if np.isfinite(e).all() else np.nan), nsp


def ssi_eval(R, p, n, dt, true, orders=None):
    orders = orders or list(range(2 * n, 2 * n + 22, 2))
    P = ssi_poles(R, p, orders, dt)
    s_true = P[2 * n]
    e_true = match_err(s_true, true)[0] if len(s_true) == n else np.nan
    e_stab, nsp = match_err(stabilized(P, orders), true)
    return e_true, e_stab, nsp


def sod_err(x, v, w):
    x = x - x.mean(0); v = v - v.mean(0)
    mu = eigh(v.T @ v, x.T @ x, eigvals_only=True)
    return np.max(np.abs(np.sqrt(np.sort(mu)) / w - 1))


# ======================================================================================== A. Farooq--Feeny
nF = 8; M = np.diag([2.] + [1.] * 7)
K = 2 * np.eye(nF) - np.eye(nF, k=1) - np.eye(nF, k=-1); K[-1, -1] = 1.0
w2, _ = eigh(K, M); wF = np.sqrt(w2); Mi = np.linalg.inv(M); T1 = 2 * np.pi / wF[0]
dt = 0.5; pF = 100; NSEED = 20; ordF = list(range(16, 64, 4))
pr(f'A. Farooq--Feeny chain: omega = {np.round(wF, 4)}, T1 = {T1:.2f}, dt = {dt}, p = {pF} block rows, {NSEED} seeds')
pr('   medians over seeds. m1: |error| of mode 1; max: worst mode. SSI16/SSI40: fixed orders 16 (true) and 40,')
pr('   poles matched to the true poles for evaluation only. stab: stabilization rule (no truth used); miss: fraction')
pr('   of records where it lost a true mode. SOD uses the exact velocity, so it is reported for noise = 0 only.')
pr(f'{"zeta1":>6s} {"T/T1":>5s} {"noise":>5s} | {"SOD m1":>8s} {"SOD max":>8s} | {"SSI16 max":>9s} | {"SSI40 m1":>8s} {"SSI40 max":>9s} | {"stab max":>8s} {"miss":>5s}')
resA = []
t0 = time.time()


def per_mode(est, true, tol=0.2):
    return assign(est, true, tol)[0]


for z1 in (0.027, 0.8):
    c = 2 * z1 * wF[0]
    Ac = np.block([[np.zeros((nF, nF)), np.eye(nF)], [-Mi @ K, -c * np.eye(nF)]])
    G = np.vstack([np.zeros((nF, nF)), Mi]); W = np.zeros((nF, nF)); W[0, 0] = 1.0
    P = lyap(Ac, -G @ W @ G.T); Ad = expm(Ac * dt); Qd = P - Ad @ P @ Ad.T
    Qd = (Qd + Qd.T) / 2; ev, EV = np.linalg.eigh(Qd); Lq = EV * np.sqrt(np.clip(ev, 0, None))   # Qd is near rank one
    Lp = cholesky(P, lower=True)
    s_true = np.linalg.eigvals(Ac); s_true = s_true[s_true.imag > 0]; s_true = s_true[np.argsort(np.abs(s_true))]
    for L in (100, 1000, 10000):
        N = int(L * T1 / dt)
        for nl in (0.0, 0.01):
            E = []; miss16 = []
            for seed in range(NSEED):
                rng = np.random.default_rng([seed, L, int(1e3 * z1)])   # independent streams per case
                Z = np.empty((N, 2 * nF)); z = Lp @ rng.standard_normal(2 * nF)
                Wn = rng.standard_normal((N, 2 * nF)) @ Lq.T
                for k in range(N):
                    Z[k] = z; z = Ad @ z + Wn[k]
                x, v = Z[:, :nF], Z[:, nF:]
                y = x + nl * x.std(0) * rng.standard_normal(x.shape)
                if nl == 0:
                    xs = x - x.mean(0); vs = v - v.mean(0)
                    eS = np.sqrt(np.sort(eigh(vs.T @ vs, xs.T @ xs, eigvals_only=True))) / wF - 1
                else:
                    eS = np.full(nF, np.nan)
                Pp = ssi_poles(corr(y, 2 * pF + 1), pF, ordF, dt)
                p16 = per_mode(Pp[16], s_true); miss16.append(~np.isfinite(p16))
                e16 = np.max(np.abs(p16)) if np.isfinite(p16).all() else np.nan
                e40 = per_mode(Pp[40], s_true)
                est, _ = match_err(stabilized(Pp, ordF), s_true)
                E.append([abs(eS[0]), np.max(np.abs(eS)), e16, abs(e40[0]),
                          np.max(np.abs(e40)) if np.isfinite(e40).all() else np.nan, est])
            E = np.array(E)
            md = lambda a: f'{np.nanmedian(a):8.1e}' if np.isfinite(a).any() else f'{"--":>8s}'
            miss = np.isnan(E[:, 5]).mean()
            pr(f'{z1:6.3f} {L:5d} {nl:5.2f} | {md(E[:, 0])} {md(E[:, 1])} | {md(E[:, 2]):>9s} | {md(E[:, 3])} {md(E[:, 4]):>9s} | '
               f'{md(E[:, 5])} {miss:5.2f}   (SSI40 all modes matched in {np.isfinite(E[:, 4]).mean():.2f} of records)')
            m16 = np.array(miss16).mean(0)
            pr(f'{"":19s}   SSI40 m1 matched in {np.isfinite(E[:, 3]).mean():.2f} of records; order 16 missed modes '
               f'(fraction of records per mode 1..8): {np.round(m16, 2).tolist()}')
            resA.append([z1, L, nl, *np.nanmedian(E, 0), miss])
pr(f'   (elapsed {time.time() - t0:.0f} s)')

# ======================================================================================== B. coupled pendulum
from model import matrices, lnm, stationary_cov, state_matrix
from fast import heun_noise, params
R_ = 0.9; zb, d = 0.01, 0.5
from model import W0
c_piv = (2 * zb * W0 * (1 + d), 2 * zb * W0 * R_**2 * (1 - d))     # as dashpots() in pend2/p1_random.py
M, K, C, b = matrices(R_, c_piv)
wP, _ = lnm(M, K)
Acp = state_matrix(M, K, C)
sP = np.linalg.eigvals(Acp); sP = sP[sP.imag > 0]; sP = sP[np.argsort(np.abs(sP))]
pr(f'\nB. Coupled pendulum r = {R_}, zeta_b = {zb}, d = {d}: LNM omega = {np.round(wP, 5)} rad/s; |s| = {np.round(np.abs(sP), 5)}; '
   f'max | |s|/omega - 1 | = {np.max(np.abs(np.abs(sP) / wP - 1)):.1e}')
FS, UP, DEC = 2048.0, 4, 80
dtd = DEC / FS; pP = 64
# B0: exact output correlations of the linear base-forced model (displacement outputs), sampled at dtd
Pst = stationary_cov(M, K, C, np.outer(b, b)); Ad = expm(Acp * dtd); Cd = np.hstack([np.eye(2), np.zeros((2, 2))])
Gd = Ad @ Pst @ Cd.T
Rex = [Cd @ Pst @ Cd.T] + [Cd @ np.linalg.matrix_power(Ad, k - 1) @ Gd for k in range(1, 2 * pP + 2)]
e1, e2, nsp = ssi_eval(Rex, pP, 2, dtd, sP)
mu = eigh(Pst[2:, 2:], Pst[:2, :2], eigvals_only=True)
pr(f'B0 exact correlations: SSI true order {e1:.1e}, stabilized {e2:.1e}; SOD (exact covariances) '
   f'{np.max(np.abs(np.sqrt(mu) / wP - 1)):.2e}')
# failure control: white sensor noise enters R_0 only. The correct Toeplitz build (R_{i+j+1}, R_{i+j+2}) never uses
# R_0 and must stay exact; a build that uses R_0 (H0 = [R_{i+j}], H1 = [R_{i+j+1}]) must fail.
Rn = [Rex[0] + 0.01 * np.diag(np.diag(Rex[0]))] + Rex[1:]
ok = ssi_eval(Rn, pP, 2, dtd, sP)[0]
def _mut(R, p, o, dt):
    H0 = np.block([[R[i + j] for j in range(p)] for i in range(p)]); H1 = np.block([[R[i + j + 1] for j in range(p)] for i in range(p)])
    U, S, Vt = svd(H0); Si = np.diag(S[:o]**-0.5); A = Si @ U[:, :o].T @ H1 @ Vt[:o].T @ Si
    z = np.log(np.linalg.eigvals(A).astype(complex)) / dt; return z[z.imag > 0]
bad = match_err(_mut(Rn, pP, 4, dtd), sP)[0]
pr(f'   failure control (1% sensor noise in R_0): correct build {ok:.1e}; build using R_0 {bad:.1e} (must be >> 1e-12)')
if not (ok < 1e-10 and (not np.isfinite(bad) or bad > 1e-8)): raise SystemExit('FAILURE CONTROL DID NOT BEHAVE AS EXPECTED')
pr(f'   records: fs {FS:.0f} Hz decimated by {DEC} to {FS / DEC:.1f} Hz for SSI; p = {pP} block rows ({pP * dtd:.1f} s)')
pr(f'{"RMS":>4s} {"data":>8s} {"SOD err1":>9s} {"SOD err2":>9s} {"SSI(4) err1":>11s} {"err2":>9s} {"SSI stab err1":>13s} {"err2":>9s} {"spur":>4s}')
QD = np.radians(0.045); Ppar = params(R_, c=c_piv); l1 = Ppar[8]
Slin = stationary_cov(M, K, C, np.outer(b, b) / l1**2)
resB = []
for rms in (3.0, 15.0):
    qa = (np.radians(rms) / np.sqrt(Slin[0, 0]))**2
    Y = heun_noise(np.zeros(4), Ppar, qa, np.zeros((2, 2)), 1 / (FS * UP), int(1200.0 * FS * UP), UP, 7)[int(60 * FS):]
    X, V = Y[:, :2], Y[:, 2:]
    Xq = QD * np.round(X / QD)
    Vsg = savgol_filter(Xq, 61, 3, deriv=1, delta=1 / FS, axis=0)
    for lab, XX, VV in (('exact', X, V), ('encoder', Xq, Vsg)):
        xs = XX - XX.mean(0); vs = VV - VV.mean(0)
        eSOD = np.sqrt(np.sort(eigh(vs.T @ vs, xs.T @ xs, eigvals_only=True))) / wP - 1
        yd = decimate(decimate(XX, 8, ftype='fir', axis=0, zero_phase=True), 10, ftype='fir', axis=0, zero_phase=True)
        orders = list(range(4, 26, 2))
        Pp = ssi_poles(corr(yd, 2 * pP + 1), pP, orders, dtd)
        st = np.sort(np.abs(Pp[4])); et = st / np.abs(sP) - 1 if len(st) == 2 else np.full(2, np.nan)
        ks = stabilized(Pp, orders)
        es, nsp = assign(ks, sP)
        pr(f'{rms:4.0f} {lab:>8s} {eSOD[0]:+9.2e} {eSOD[1]:+9.2e} {et[0]:+11.2e} {et[1]:+9.2e} {es[0]:+13.2e} {es[1]:+9.2e} {nsp:4d}')
        resB.append([rms, lab == 'encoder', *eSOD, *et, *es])
    a, b_ = np.array(resB[-2][4:]), np.array(resB[-1][4:])
    pr(f'     encoder minus exact, SSI errors (true order 1,2; stabilized 1,2): {np.round(b_ - a, 9).tolist()}')
np.savez(os.path.join(H, 't35.npz'), A=np.array(resA), B=np.array(resB))
OUT.close()
