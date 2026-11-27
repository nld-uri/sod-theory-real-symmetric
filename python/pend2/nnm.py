"""Nonlinear normal modes of the conservative coupled pendulum (any length ratio r) by shooting.

Synchronous NNM orbits start from rest at the turning point theta(0) = (a1, a2) and, by time reversibility, return to
rest at T/2: thetadot(T/2) = 0. Unknowns (a2, T) for given a1; Newton with a finite-difference Jacobian; natural
continuation in a1 with a secant predictor.
For each orbit the module returns: a1, a2, T, omega = 2 pi / T, the energy E (per unit inertia of pendulum 1),
the mean-square frequency of the orbit on its leading POD direction (rank-1 SOD of one period; a single-NNM
orbit is a curve, so the 2x2 pencil is singular for r = 1 and ill-conditioned for r near 1), the POD eigenvalue
ratio of the orbit (cond), and the modal amplitude measured as |a1|.
State vector y = (th1, th2, th1', th2'); equations as in model.rhs_factory with zero losses and no base motion.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from model import KC, W0, matrices, lnm


def rhs(r, kc=KC, w0=W0):
    J = np.array([1.0, r**2]); G = np.array([w0**2, r * w0**2])
    def f(t, y):
        th, om = y[:2], y[2:]
        s, c = np.sin(th), np.cos(th)
        return np.r_[om, (-G * s - kc * (s - s[::-1]) * c) / J]
    return f


def energy(y, r, kc=KC, w0=W0):
    th, om = y[:2], y[2:]
    J = np.array([1.0, r**2]); G = np.array([w0**2, r * w0**2])
    return 0.5 * J @ om**2 + G @ (1 - np.cos(th)) + 0.5 * kc * (np.sin(th[0]) - np.sin(th[1]))**2


def half(f, a, T, n=0):
    t_eval = None if n == 0 else np.linspace(0, T, n)
    s = solve_ivp(f, (0, T / 2 if n == 0 else T), np.r_[a, 0, 0], method='DOP853', rtol=1e-12, atol=1e-13,
                  t_eval=t_eval)
    return s


def residual(f, a1, a2, T):
    s = half(f, np.array([a1, a2]), T)
    return s.y[2:, -1]


def solve_orbit(f, a1, a2, T, tol=1e-11, it=30):
    x = np.array([a2, T])
    for _ in range(it):
        R = residual(f, a1, *x)
        if np.max(np.abs(R)) < tol:
            return x, True
        Jm = np.zeros((2, 2))
        for j in range(2):
            h = 1e-7 * max(1.0, abs(x[j]))
            xp = x.copy(); xp[j] += h
            Jm[:, j] = (residual(f, a1, *xp) - R) / h
        x = x - np.linalg.solve(Jm, R)
    return x, np.max(np.abs(residual(f, a1, *x))) < 1e-8


def orbit_stats(f, a, T, r, n=4000):
    """Configuration SOD of one exact period: mean-square frequencies (ascending) and smooth modes."""
    s = half(f, a, T, n=n)
    Y = s.y.T[:-1]                       # drop the duplicate end point (periodic sampling)
    X, V = Y[:, :2], Y[:, 2:]
    Sx, Sv = X.T @ X / len(X), V.T @ V / len(V)
    lam, U = np.linalg.eigh(Sx)
    u = U[:, -1]                          # leading POD direction: rank-1 restriction for a single-NNM orbit
    q, qd = X @ u, V @ u
    return np.sqrt(np.mean(qd**2) / np.mean(q**2)), lam[0] / lam[-1], X, V


def backbone(r, mode, amax_deg=95.0, n=60, a_start_deg=1.0, kc=KC):
    """Continue NNM `mode` (1 or 2) of the conservative pendulum pair from a1 = a_start to a1 = amax (deg).
    Returns a dict of arrays."""
    f = rhs(r, kc)
    M, K, _, _ = matrices(r, kc=kc)
    w, P = lnm(M, K)
    p = P[:, mode - 1] / P[0, mode - 1]
    a1s = np.radians(np.linspace(a_start_deg, amax_deg, n))
    out = dict(a1=[], a2=[], T=[], omega=[], E=[], msf=[], cond=[], ok=[])
    x_prev, x_pp = np.array([p[1] * a1s[0], 2 * np.pi / w[mode - 1]]), None
    for k, a1 in enumerate(a1s):
        guess = x_prev if x_pp is None else 2 * x_prev - x_pp
        if k == 0:
            guess = np.array([p[1] * a1, 2 * np.pi / w[mode - 1]])
        x, ok = solve_orbit(f, a1, *guess)
        mu, cnd, _, _ = orbit_stats(f, np.array([a1, x[0]]), x[1], r)
        out['a1'].append(a1); out['a2'].append(x[0]); out['T'].append(x[1]); out['omega'].append(2 * np.pi / x[1])
        out['E'].append(energy(np.r_[a1, x[0], 0, 0], r, kc)); out['msf'].append(mu); out['cond'].append(cnd); out['ok'].append(ok)
        x_pp, x_prev = x_prev, x
    return {k: np.array(v) for k, v in out.items()}


if __name__ == '__main__':
    for r in (1.0, 0.9):
        for m in (1, 2):
            b = backbone(r, m, n=20)
            print(f'r={r} NNM{m}: ok={b["ok"].all()}  f(1deg)={b["omega"][0]/2/np.pi:.5f} Hz  '
                  f'f(95deg)={b["omega"][-1]/2/np.pi:.5f} Hz  msf/f(95)={b["msf"][-1]/b["omega"][-1]:.5f}  a2/a1: {b["a2"][0]/b["a1"][0]:.4f} -> {b["a2"][-1]/b["a1"][-1]:.4f}  cond(95)={b["cond"][-1]:.1e}')
