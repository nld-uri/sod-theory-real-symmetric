"""Two spring-coupled pendula on a common horizontally moving base (model of the planned NLD rig).

Pendulum i: mass m, length l_i, pivot on the base, angle th_i from the downward vertical.
Coupling spring k at distance a from both pivots (horizontal spring, small stretch):
torque k a^2 (sin th_i - sin th_j) cos th_i.
Base displacement X(t): torque -m l_i Xdd cos th_i.

Divide by m l_1^2 and write r = l_2/l_1, w0^2 = g/l_1, kc = k a^2/(m l_1^2):
    th1'' * 1   + w0^2 sin th1   + kc (sin th1 - sin th2) cos th1 + R1 = -(Xdd/l_1) cos th1
    th2'' * r^2 + w0^2 r sin th2 + kc (sin th2 - sin th1) cos th2 + R2 = -(Xdd/l_1) r cos th2
State vector y = (th1, th2, th1', th2').
Linearization: M = diag(1, r^2), K = [[w0^2 + kc, -kc], [-kc, r w0^2 + kc]], C = diag(c1, c2), base vector b = (1, r).
Dissipation R_i: viscous c_i th_i' plus (optionally) the 1-DOF fit Coulomb + quadratic, scaled by the inertia of
pendulum i: r_i^2 (mu w0^2 sgn th_i' + kap |th_i'| th_i'), with sgn smoothed as tanh(th'/eps), eps = 0.02 rad/s.

Parameters from the 1-DOF rig (NLD-2026-01, free decays): w0 = 9.894 rad/s (f0 = 1.5747 Hz), mu = 0.009347 rad,
kap = 0.004519. The coupling kc is an assumption: it sets f2/f1 = 1.15 for identical pendula.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigh, eig, solve_continuous_lyapunov as lyap

W0 = 9.894                      # rad/s, 1-DOF free-decay fit
MU_C, KAP_Q = 0.009347, 0.004519  # Coulomb (rad) and quadratic coefficients, 1-DOF fit
KC = (1.15**2 - 1) / 2 * W0**2  # coupling: f2/f1 = 1.15 for identical pendula
EPS_SGN = 0.02                  # rad/s, smoothing of sgn


def matrices(r=1.0, c=(0.0, 0.0), kc=KC, w0=W0):
    M = np.diag([1.0, r**2])
    K = np.array([[w0**2 + kc, -kc], [-kc, r * w0**2 + kc]])
    C = np.diag(c).astype(float)
    b = np.array([1.0, r])
    return M, K, C, b


def state_matrix(M, K, C):
    n = len(M); Mi = np.linalg.inv(M)
    return np.block([[np.zeros((n, n)), np.eye(n)], [-Mi @ K, -Mi @ C]])


def lnm(M, K):
    w2, P = eigh(K, M)
    return np.sqrt(w2), P


def complex_modes(M, K, C):
    s, V = eig(state_matrix(M, K, C))
    keep = s.imag > 0
    s, V = s[keep], V[:, keep]
    i = np.argsort(np.abs(s))
    return s[i], V[:, i]


def stationary_cov(M, K, C, W):
    """Exact stationary covariance of y = (x, xdot) under white forcing f, <f f^T> = W delta."""
    n = len(M)
    A = state_matrix(M, K, C)
    Bm = np.vstack([np.zeros((n, n)), np.linalg.inv(M)])
    return lyap(A, -Bm @ W @ Bm.T)


def rhs_factory(r=1.0, c=(0.0, 0.0), kc=KC, w0=W0, mu=0.0, kap=0.0, xdd=None, l1=None):
    """Nonlinear equations of motion. mu, kap: Coulomb and quadratic losses (1-DOF fit values to switch on).
    xdd(t): base acceleration (m/s^2); l1 = g/w0^2 when None."""
    g = 9.80665
    l1 = g / w0**2 if l1 is None else l1
    J = np.array([1.0, r**2])
    G = np.array([w0**2, r * w0**2])
    cv = np.asarray(c, float)

    def f(t, y):
        th, om = y[:2], y[2:]
        s, co = np.sin(th), np.cos(th)
        tq = -G * s - kc * (s - s[::-1]) * co - cv * om
        tq -= J * (mu * w0**2 * np.tanh(om / EPS_SGN) + kap * np.abs(om) * om)
        if xdd is not None:
            tq -= (xdd(t) / l1) * np.array([1.0, r]) * co
        return np.r_[om, tq / J]
    return f


def simulate(f, y0, fs, T, rtol=1e-10, atol=1e-12):
    t = np.arange(int(round(T * fs)) + 1) / fs
    sol = solve_ivp(f, (0, t[-1]), y0, method='DOP853', t_eval=t, rtol=rtol, atol=atol)
    Y = sol.y.T
    Yd = np.array([f(tt, yy) for tt, yy in zip(t, Y)])
    return t, Y, Yd


def equal_energy_ic(M, K, E=None, A1=None, rng=None, phases=None):
    """Band-limited equal-energy IC over both LNMs (project convention): each mode holds energy E at t = 0.
    A1 (rad) sets E from a target peak angle of LNM 1 instead. Random phases unless given."""
    w, P = lnm(M, K)
    if E is None:
        E = 0.5 * (w[0] * A1 / np.max(np.abs(P[:, 0])))**2
    rng = np.random.default_rng(0) if rng is None else rng
    ph = rng.uniform(0, 2 * np.pi, 2) if phases is None else np.asarray(phases)
    a = np.sqrt(2 * E) / w
    q, qd = a * np.cos(ph), -a * w * np.sin(ph)
    return np.r_[P @ q, P @ qd]
