"""Baseline M7(b): covariance-driven stochastic subspace identification (SSI-COV) on finite random-response records,
beside displacement-only and exact-velocity SOD on the same records. Two forcing--damping mismatch cases.

SSI-COV (Peeters & De Roeck 1999), displacement outputs only:
  R_k = (1/(N-k)) sum_j y_{j+k} y_j^T, k = 1..2p;  block Toeplitz H0 = [R_{i+j+1}], H1 = [R_{i+j+2}], i,j = 0..p-1;
  SVD of H0 truncated at order o: A_d = S^-1/2 U^T H1 V S^-1/2, C_d = first m rows of U S^1/2;
  poles s = ln(z)/dt (upper half plane), mode shapes phi_k = C_d v_k.
  Model order: (i) true order 2n; (ii) multi-order stabilization-diagram clustering with MAC consistency:
    orders 16..60 step 4 (8-DOF chain) or 4..24 step 2 (pendulum); a pole at o_k is stable relative to o_{k-1}
    if |df/f| <= 0.01, |dzeta| <= max(0.05*zeta, 0.005), MAC(phi_a, phi_b) >= 0.95, and 0 < zeta < 1.
    Stable poles across orders are clustered via complete-linkage agglomerative clustering on
      d = |df / f_avg| / 0.02 + (1 - MAC) / 0.05  (threshold 1.0),
    retaining clusters spanning at least k_min = 4 distinct orders, represented by median |s| and zeta.
  For evaluation only, true and estimated poles are matched one-to-one (Hungarian algorithm) on
    | |s^|/|s| - 1 | + |zeta^ - zeta| (accepted if <= 0.2); an unmatched true pole counts as missed.
  Failure control: white sensor noise in R_0 must leave the correct build exact and break a build that uses R_0.

A. Farooq--Feeny 8-DOF chain (M = diag(2,1,...,1), unit springs, fixed at one end, C = cM_0 -> cI? Ac uses -c*I,
   white force at mass 1), zeta_1 = 0.027 and 0.8. Exact discrete-time simulation (numba-compiled recursion,
   stationary start), p = 100 block rows at dt = 0.5, records of 100, 1000, 10000 T1, 20 seeds, noise 0 and 1%:
   A1: dt = 0.5 (~6.4 spp for mode 8; lag-3 exceeds pi/2). Reports exact-v SOD (0% noise), lag-1 CD SOD (0%, 1%),
       and SG(5) SOD (low-spp limit) alongside SSI16, SSI40, and MAC-clustered SSI.
   A2: dt = 0.1 (~32.1 spp for mode 8; w_8 tau = 0.588 < pi/2 for lag-3, and band-tuned SG(11) cutoff 3.16 f_max).
       Runs displacement-only lag-3 CD and SG(11) at dt = 0.1, and decimates the exact same 0% and 1%-noise records
       by 5 to dt = 0.5 for SSI-COV.
B. Coupled pendulum, r = 0.9, viscous pivots zeta_b = 0.01, d = 0.5, white base acceleration:
   B0 exact linear correlations + R_0 failure control.
   B1 20 realizations (seeds 0..19, 1200 s minus 60 s, 3 and 15 deg RMS), exact and 0.045 deg encoder angles,
   decimated 2048 -> 25.6 Hz for SSI-COV.

Writes out_t35.txt and t35.npz."""
import os
import sys
import time
import warnings
import numpy as np
from numba import njit
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.linalg import cholesky, eigh, expm, solve_continuous_lyapunov as lyap, svd
from scipy.optimize import linear_sum_assignment
from scipy.signal import decimate, savgol_coeffs, savgol_filter
from scipy.spatial.distance import squareform

warnings.filterwarnings("ignore")

H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(H, "pend2"))

OUT = open(os.path.join(H, "out_t35.txt"), "w")


def pr(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.write(s + "\n")
    OUT.flush()


@njit(cache=True)
def sim_linear(z0, Ad, Wn):
    """Exact discrete-time linear state recursion z_{k+1} = Ad z_k + w_k."""
    N, n = Wn.shape
    Z = np.empty((N, n))
    z = z0.copy()
    for k in range(N):
        Z[k] = z
        z = Ad @ z + Wn[k]
    return Z


def corr(y, kmax):
    y = y - y.mean(0)
    N = len(y)
    return [y[k:].T @ y[:N - k] / (N - k) for k in range(kmax + 1)]


def ssi_poles(R, p, orders, dt):
    """Return dict o -> (s, Phi) where Phi columns are mode shapes C_d v_k from U[:m, :o] S[:o]^1/2."""
    m = R[0].shape[0]
    H0 = np.block([[R[i + j + 1] for j in range(p)] for i in range(p)])
    H1 = np.block([[R[i + j + 2] for j in range(p)] for i in range(p)])
    U, S, Vt = svd(H0)
    tol_s = max(S[0] * 1e-14, 1e-30)
    n_pos = int(np.sum(S > tol_s))
    out = {}
    for o in orders:
        r = min(o, n_pos)
        if r == 0:
            out[o] = (np.array([], dtype=complex), np.zeros((m, 0), dtype=complex))
            continue
        Si = np.diag(S[:r] ** -0.5)
        A = Si @ U[:, :r].T @ H1 @ Vt[:r].T @ Si
        Cd_est = U[:m, :r] * np.sqrt(S[:r])[None, :]
        lam, V = np.linalg.eig(A)
        valid = np.abs(lam) > 1e-12
        lam = lam[valid]
        V = V[:, valid]
        s = np.log(lam.astype(complex)) / dt
        Phi = Cd_est @ V
        keep = s.imag > 0
        out[o] = (s[keep], Phi[:, keep])
    return out


def zeta(s):
    return -s.real / np.abs(s)


def mac_mat(PhiA, PhiB):
    """Pairwise Modal Assurance Criterion between columns of PhiA and PhiB."""
    num = np.abs(PhiA.conj().T @ PhiB) ** 2
    na = np.sum(np.abs(PhiA) ** 2, axis=0)[:, None]
    nb = np.sum(np.abs(PhiB) ** 2, axis=0)[None, :]
    den = na * nb
    return np.where(den > 0, num / den, 0.0)


def stabilized(P, orders, k_min=4, ftol=0.01, ztol=0.05, mactol=0.95):
    """Multi-order stabilization-diagram clustering with MAC consistency.

    Marks poles at order o_k stable relative to o_{k-1} if |df/f| <= ftol, |dzeta| <= max(ztol*zeta, 0.005),
    MAC >= mactol, and 0 < zeta < 1. Clusters stable poles via complete-linkage agglomerative clustering on
    d = |df / f_avg| / 0.02 + (1 - MAC) / 0.05 (threshold 1.0), retaining clusters spanning >= k_min distinct
    orders, and returns representative poles (median |s| and median zeta).
    """
    stable_s, stable_phi, stable_ord = [], [], []
    for k in range(1, len(orders)):
        s_prev, phi_prev = P[orders[k - 1]]
        s_curr, phi_curr = P[orders[k]]
        if len(s_prev) == 0 or len(s_curr) == 0:
            continue
        M_mac = mac_mat(phi_curr, phi_prev)
        f_curr = np.abs(s_curr)
        f_prev = np.abs(s_prev)
        z_curr = zeta(s_curr)
        z_prev = zeta(s_prev)
        valid_prev = (z_prev > 0) & (z_prev < 1)
        z_lim = np.maximum(ztol * z_prev, 0.005)
        for i in range(len(s_curr)):
            zc = z_curr[i]
            if not (0.0 < zc < 1.0):
                continue
            df = np.abs(f_curr[i] - f_prev) / f_prev
            dz = np.abs(zc - z_prev)
            if np.any((df <= ftol) & (dz <= z_lim) & (M_mac[i] >= mactol) & valid_prev):
                stable_s.append(s_curr[i])
                stable_phi.append(phi_curr[:, i])
                stable_ord.append(orders[k])
    if len(stable_s) == 0:
        return np.array([], dtype=complex)
    stable_s = np.array(stable_s)
    stable_phi = np.column_stack(stable_phi)
    stable_ord = np.array(stable_ord)
    if len(stable_s) == 1:
        return stable_s if k_min <= 1 else np.array([], dtype=complex)

    f_all = np.abs(stable_s)
    f_avg = 0.5 * (f_all[:, None] + f_all[None, :])
    df_mat = np.abs(f_all[:, None] - f_all[None, :]) / f_avg
    M_all = np.clip(mac_mat(stable_phi, stable_phi), 0.0, 1.0)
    D = df_mat / 0.02 + (1.0 - M_all) / 0.05
    np.fill_diagonal(D, 0.0)
    D = 0.5 * (D + D.T)
    Z = linkage(squareform(D, checks=False), method="complete")
    labels = fcluster(Z, t=1.0, criterion="distance")

    out_s = []
    for cid in np.unique(labels):
        idx = np.where(labels == cid)[0]
        if len(np.unique(stable_ord[idx])) >= k_min:
            ms = float(np.median(np.abs(stable_s[idx])))
            mz = float(np.median(zeta(stable_s[idx])))
            if 0.0 < mz < 1.0:
                out_s.append(ms * (-mz + 1j * np.sqrt(1.0 - mz ** 2)))
    return np.array(out_s, dtype=complex)


def assign(est, true, tol=0.2):
    """Evaluation only: one-to-one matching (Hungarian algorithm) on ||s^|/|s|-1| + |zeta^-zeta|."""
    e = np.full(len(true), np.nan)
    if len(est) == 0:
        return e, 0
    D = np.array([[abs(abs(a) / abs(t) - 1) + abs(zeta(a) - zeta(t)) for a in est] for t in true])
    r, c = linear_sum_assignment(D)
    ok = 0
    for i, j in zip(r, c):
        if D[i, j] <= tol:
            e[i] = abs(est[j]) / abs(true[i]) - 1
            ok += 1
    return e, len(est) - ok


def match_err(est, true, tol=0.2):
    e, nsp = assign(est, true, tol)
    return (np.max(np.abs(e)) if np.isfinite(e).all() else np.nan), nsp


def ssi_eval(R, p, n, dt, true, orders=None):
    orders = orders or list(range(2 * n, 2 * n + 22, 2))
    P = ssi_poles(R, p, orders, dt)
    s_true = P[2 * n][0]
    e_true = match_err(s_true, true)[0] if len(s_true) == n else np.nan
    e_stab, nsp = match_err(stabilized(P, orders), true)
    return e_true, e_stab, nsp


def sod_exact_v(x, v, w):
    xs = x - x.mean(0)
    vs = v - v.mean(0)
    mu = eigh(vs.T @ vs / len(vs), xs.T @ xs / len(xs), eigvals_only=True)
    return np.sqrt(np.maximum(np.sort(mu), 0.0)) / w - 1.0


def sod_lag_cd(y, dt, w, lag=1):
    """Displacement-only lagged central-difference SOD with exact CD arcsin gain correction."""
    yc = y - y.mean(0)
    x = yc[1:-1]
    v = (yc[2:] - yc[:-2]) / (2.0 * dt)
    if lag == 0:
        Sx = x.T @ x / len(x)
        Sv = v.T @ v / len(v)
    else:
        Sx = 0.5 * (x[:-lag].T @ x[lag:] + x[lag:].T @ x[:-lag]) / (len(x) - lag)
        Sv = 0.5 * (v[:-lag].T @ v[lag:] + v[lag:].T @ v[:-lag]) / (len(v) - lag)
    mu = eigh(Sv, Sx, eigvals_only=True)
    wt = np.sqrt(np.maximum(np.sort(mu), 0.0))
    wh = np.arcsin(np.minimum(wt * dt, 1.0)) / dt
    return wh / w - 1.0


def sod_sg(y, dt, w, win):
    """Displacement-only cubic Savitzky--Golay SOD."""
    yc = y - y.mean(0)
    m = win // 2
    x = yc[m:-m]
    v = savgol_filter(yc, win, 3, deriv=1, delta=dt, axis=0)[m:-m]
    mu = eigh(v.T @ v / len(v), x.T @ x / len(x), eigvals_only=True)
    return np.sqrt(np.maximum(np.sort(mu), 0.0)) / w - 1.0


def sg_cutoff_ratio(win, spp, order=3, nfft=1 << 16):
    h = savgol_coeffs(win, order)
    H_f = np.abs(np.fft.rfft(h, nfft))
    f = np.arange(len(H_f)) / nfft
    k = int(np.argmax(H_f < 1.0 / np.sqrt(2.0)))
    return float(f[k] * spp)


# ======================================================================================== A. Farooq--Feeny
nF = 8
M_F = np.diag([2.0] + [1.0] * 7)
K_F = 2.0 * np.eye(nF) - np.eye(nF, k=1) - np.eye(nF, k=-1)
K_F[-1, -1] = 1.0
w2, _ = eigh(K_F, M_F)
wF = np.sqrt(w2)
Mi_F = np.linalg.inv(M_F)
T1 = 2.0 * np.pi / wF[0]
pF = 100
NSEED = 20
ordF = list(range(16, 64, 4))

md = lambda a: f"{np.nanmedian(a):8.1e}" if np.isfinite(a).any() else f'{"--":>8s}'


def run_ff(dt_sim, sg_win, lag_cd, dec_for_ssi=1):
    dt_ssi = dt_sim * dec_for_ssi
    spp8 = 2.0 * np.pi / (wF[-1] * dt_sim)
    sg_cut = sg_cutoff_ratio(sg_win, spp8)
    pr(f"\nA (dt_sim={dt_sim}, spp8={spp8:.1f}, lag_cd={lag_cd} -> w8*tau={wF[-1]*lag_cd*dt_sim:.3f} rad, "
       f"SG({sg_win}) cutoff={sg_cut:.2f} f_max, dt_ssi={dt_ssi}, p={pF}, {NSEED} seeds)")
    pr(f'{"zeta1":>6s} {"T/T1":>5s} {"noise":>5s} | {"SODex m1":>8s} {"SODex mx":>8s} | '
       f'{"CDlag m1":>8s} {"CDlag mx":>8s} | {"SG m1":>8s} {"SG mx":>8s} | '
       f'{"SSI16 mx":>8s} {"SSI40 m1":>8s} {"SSI40 mx":>8s} | {"stab mx":>8s} {"miss":>5s}')
    rows_out = []
    t0 = time.time()
    for z1 in (0.027, 0.8):
        c = 2.0 * z1 * wF[0]
        Ac = np.block([[np.zeros((nF, nF)), np.eye(nF)], [-Mi_F @ K_F, -c * np.eye(nF)]])
        G = np.vstack([np.zeros((nF, nF)), Mi_F])
        W = np.zeros((nF, nF))
        W[0, 0] = 1.0
        P = lyap(Ac, -G @ W @ G.T)
        Ad = expm(Ac * dt_sim)
        Qd = P - Ad @ P @ Ad.T
        Qd = 0.5 * (Qd + Qd.T)
        ev, EV = np.linalg.eigh(Qd)
        Lq = EV * np.sqrt(np.clip(ev, 0.0, None))
        Lp = cholesky(P, lower=True)
        s_true = np.linalg.eigvals(Ac)
        s_true = s_true[s_true.imag > 0]
        s_true = s_true[np.argsort(np.abs(s_true))]
        for L in (100, 1000, 10000):
            N = int(L * T1 / dt_sim)
            E0, E1 = [], []
            for seed in range(NSEED):
                rng = np.random.default_rng([seed, L, int(1e3 * z1)])
                z0 = Lp @ rng.standard_normal(2 * nF)
                Wn = rng.standard_normal((N, 2 * nF)) @ Lq.T
                Z = sim_linear(z0, Ad, Wn)
                x, v = Z[:, :nF], Z[:, nF:]
                e_ex = sod_exact_v(x, v, wF)
                # Zero noise and 1% noise share Z; draw noise consistently
                for nl, store in ((0.0, E0), (0.01, E1)):
                    if nl == 0.0:
                        y = x
                        ex_row = [abs(e_ex[0]), np.max(np.abs(e_ex))]
                    else:
                        y = x + nl * x.std(0) * rng.standard_normal(x.shape)
                        ex_row = [np.nan, np.nan]
                    e_cd = sod_lag_cd(y, dt_sim, wF, lag=lag_cd)
                    e_sg = sod_sg(y, dt_sim, wF, win=sg_win)
                    yd = decimate(y, dec_for_ssi, ftype="fir", axis=0, zero_phase=True) if dec_for_ssi > 1 else y
                    Pp = ssi_poles(corr(yd, 2 * pF + 1), pF, ordF, dt_ssi)
                    p16 = assign(Pp[16][0], s_true)[0]
                    e16 = np.max(np.abs(p16)) if np.isfinite(p16).all() else np.nan
                    e40 = assign(Pp[40][0], s_true)[0]
                    est, _ = match_err(stabilized(Pp, ordF), s_true)
                    store.append([
                        *ex_row,
                        abs(e_cd[0]), np.max(np.abs(e_cd)),
                        abs(e_sg[0]), np.max(np.abs(e_sg)),
                        e16,
                        abs(e40[0]),
                        np.max(np.abs(e40)) if np.isfinite(e40).all() else np.nan,
                        est,
                    ])
            for nl, E in ((0.0, E0), (0.01, E1)):
                E = np.array(E)
                miss = float(np.isnan(E[:, 9]).mean())
                pr(f"{z1:6.3f} {L:5d} {nl:5.2f} | {md(E[:,0])} {md(E[:,1])} | "
                   f"{md(E[:,2])} {md(E[:,3])} | {md(E[:,4])} {md(E[:,5])} | "
                   f"{md(E[:,6])} {md(E[:,7])} {md(E[:,8])} | {md(E[:,9])} {miss:5.2f}")
                rows_out.append([dt_sim, z1, L, nl, *np.nanmedian(E, 0), miss])
    pr(f"   (elapsed {time.time() - t0:.1f} s)")
    return np.array(rows_out)


pr(f"A. Farooq--Feeny 8-DOF chain: omega = {np.round(wF, 4)}, T1 = {T1:.2f}")
resA_05 = run_ff(dt_sim=0.5, sg_win=5, lag_cd=1, dec_for_ssi=1)
resA_01 = run_ff(dt_sim=0.1, sg_win=11, lag_cd=3, dec_for_ssi=5)

# ======================================================================================== B. coupled pendulum
from model import W0, lnm, matrices, state_matrix, stationary_cov
from fast import heun_noise, params

R_ = 0.9
zb, d = 0.01, 0.5
c_piv = (2 * zb * W0 * (1 + d), 2 * zb * W0 * R_ ** 2 * (1 - d))
M_P, K_P, C_P, b_P = matrices(R_, c_piv)
wP, _ = lnm(M_P, K_P)
Acp = state_matrix(M_P, K_P, C_P)
sP = np.linalg.eigvals(Acp)
sP = sP[sP.imag > 0]
sP = sP[np.argsort(np.abs(sP))]
pr(f"\nB. Coupled pendulum r = {R_}, zeta_b = {zb}, d = {d}: LNM omega = {np.round(wP, 5)} rad/s; "
   f"|s| = {np.round(np.abs(sP), 5)}; max | |s|/omega - 1 | = {np.max(np.abs(np.abs(sP) / wP - 1)):.1e}")

FS, UP, DEC = 2048.0, 4, 80
dtd = DEC / FS
pP = 64
Pst = stationary_cov(M_P, K_P, C_P, np.outer(b_P, b_P))
Ad_p = expm(Acp * dtd)
Cd_p = np.hstack([np.eye(2), np.zeros((2, 2))])
Gd_p = Ad_p @ Pst @ Cd_p.T
Rex = [Cd_p @ Pst @ Cd_p.T] + [Cd_p @ np.linalg.matrix_power(Ad_p, k - 1) @ Gd_p for k in range(1, 2 * pP + 2)]
e1, e2, nsp0 = ssi_eval(Rex, pP, 2, dtd, sP)
mu0 = eigh(Pst[2:, 2:], Pst[:2, :2], eigvals_only=True)
pr(f"B0 exact correlations: SSI true order {e1:.1e}, stabilized {e2:.1e} (spur {nsp0}); "
   f"SOD (exact covariances) {np.max(np.abs(np.sqrt(mu0) / wP - 1)):.2e}")

Rn = [Rex[0] + 0.01 * np.diag(np.diag(Rex[0]))] + Rex[1:]
ok = ssi_eval(Rn, pP, 2, dtd, sP)[0]
ok_stab = ssi_eval(Rn, pP, 2, dtd, sP)[1]


def _mut(R, p, o, dt):
    H0 = np.block([[R[i + j] for j in range(p)] for i in range(p)])
    H1 = np.block([[R[i + j + 1] for j in range(p)] for i in range(p)])
    U, S, Vt = svd(H0)
    Si = np.diag(S[:o] ** -0.5)
    A = Si @ U[:, :o].T @ H1 @ Vt[:o].T @ Si
    z = np.log(np.linalg.eigvals(A).astype(complex)) / dt
    return z[z.imag > 0]


bad = match_err(_mut(Rn, pP, 4, dtd), sP)[0]
pr(f"   failure control (1% sensor noise in R_0): correct build SSI(4) {ok:.1e}, stab {ok_stab:.1e}; "
   f"build using R_0 {bad:.1e} (must be >> 1e-12)")
if not (ok < 1e-10 and ok_stab < 1e-10 and (not np.isfinite(bad) or bad > 1e-8)):
    raise SystemExit("FAILURE CONTROL DID NOT BEHAVE AS EXPECTED")

QD = np.radians(0.045)
Ppar = params(R_, c=c_piv)
l1 = Ppar[8]
Slin = stationary_cov(M_P, K_P, C_P, np.outer(b_P, b_P) / l1 ** 2)
ordP = list(range(4, 26, 2))
N_SEEDS_B = 20

pr(f"\nB1. Coupled pendulum random base excitation: {N_SEEDS_B} realizations (seeds 0..{N_SEEDS_B-1}), "
   f"fs {FS:.0f} Hz decimated by {DEC} to {FS / DEC:.1f} Hz for SSI-COV; p = {pP} block rows ({pP * dtd:.1f} s)")


def _iqr_fmt(arr):
    q25, q50, q75 = np.nanpercentile(arr, [25, 50, 75])
    return f"{q50:+.3e} [{q25:+.3e}, {q75:+.3e}] (IQR {q75 - q25:.2e})"


resB = {}
for rms in (3.0, 15.0):
    qa = (np.radians(rms) / np.sqrt(Slin[0, 0])) ** 2
    pr(f"\n  RMS target = {rms:.0f} deg:")
    for lab in ("exact", "encoder"):
        eSOD_all, et_all, es_all, nsp_all = [], [], [], []
        for seed in range(N_SEEDS_B):
            Y = heun_noise(np.zeros(4), Ppar, qa, np.zeros((2, 2)), 1 / (FS * UP), int(1200.0 * FS * UP), UP, seed)[int(60 * FS):]
            X, V = Y[:, :2], Y[:, 2:]
            if lab == "exact":
                XX, VV = X, V
            else:
                XX = QD * np.round(X / QD)
                VV = savgol_filter(XX, 61, 3, deriv=1, delta=1.0 / FS, axis=0)
            xs = XX - XX.mean(0)
            vs = VV - VV.mean(0)
            eSOD = np.sqrt(np.sort(eigh(vs.T @ vs, xs.T @ xs, eigvals_only=True))) / wP - 1.0
            yd = decimate(decimate(XX, 8, ftype="fir", axis=0, zero_phase=True), 10, ftype="fir", axis=0, zero_phase=True)
            Pp = ssi_poles(corr(yd, 2 * pP + 1), pP, ordP, dtd)
            et, _ = assign(Pp[4][0], sP)
            ks = stabilized(Pp, ordP)
            es, nsp = assign(ks, sP)
            eSOD_all.append(eSOD)
            et_all.append(et)
            es_all.append(es)
            nsp_all.append(nsp)
        eSOD_all = np.array(eSOD_all)
        et_all = np.array(et_all)
        es_all = np.array(es_all)
        nsp_all = np.array(nsp_all)
        miss_t = np.isnan(et_all).any(1).mean()
        miss_s = np.isnan(es_all).any(1).mean()
        pr(f"    {lab:7s} SOD err1      : {_iqr_fmt(eSOD_all[:, 0])}")
        pr(f"    {lab:7s} SOD err2      : {_iqr_fmt(eSOD_all[:, 1])}")
        pr(f"    {lab:7s} SSI(4) err1   : {_iqr_fmt(et_all[:, 0])}  (miss {miss_t:.2f})")
        pr(f"    {lab:7s} SSI(4) err2   : {_iqr_fmt(et_all[:, 1])}")
        pr(f"    {lab:7s} SSI stab err1 : {_iqr_fmt(es_all[:, 0])}  (miss {miss_s:.2f}, med spur {np.median(nsp_all):.0f})")
        pr(f"    {lab:7s} SSI stab err2 : {_iqr_fmt(es_all[:, 1])}")
        key = f"B_{int(rms)}_{lab}"
        resB[f"{key}_sod"] = eSOD_all
        resB[f"{key}_ssi4"] = et_all
        resB[f"{key}_stab"] = es_all
        resB[f"{key}_nsp"] = nsp_all

np.savez(os.path.join(H, "t35.npz"), A=resA_05, A_05=resA_05, A_01=resA_01, **resB)
OUT.close()
