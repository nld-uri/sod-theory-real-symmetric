"""Compiled integrators for the coupled pendulum (numba). Same equations as model.rhs_factory:

  J_i th_i'' = -G_i sin th_i - kc (sin th_i - sin th_j) cos th_i - c_i th_i'
               - J_i s_i (mu w0^2 tanh(th_i'/eps) + kap |th_i'| th_i')  - (a(t)/l1) b_i cos th_i + f_i(t)
  J = (1, r^2), G = w0^2 (1, r), b = (1, r), s = (1, loss2) scales the 1-DOF Coulomb + quadratic losses.
State vector y = (th1, th2, th1', th2').  a(t): base acceleration (m/s^2).  f(t): pivot torque noise per unit
inertia of pendulum 1 (rad/s^2 units after division by J).

rk4_sine : fixed-step RK4, harmonic base displacement X0 sin(2 pi fd t), so a = -(2 pi fd)^2 X0 sin(2 pi fd t).
heun_noise: stochastic Heun for white base acceleration (intensity qa, <a a> = qa delta) and white pivot torques
           (Cholesky factor Lw of the 2x2 torque intensity W, <f f^T> = W delta). The noise multiplies functions of
           angle only, so the Ito and Stratonovich readings coincide and Heun converges to the Ito solution.
Both return samples every `dec` steps.
"""
import numpy as np
from numba import njit

G0 = 9.80665


@njit(cache=True)
def _acc(th1, th2, w1, w2, a, P):
    r, kc, w0, c1, c2, mu, kap, eps, l1, s2 = P[0], P[1], P[2], P[3], P[4], P[5], P[6], P[7], P[8], P[9]
    J2 = r * r
    s1, s2_ = np.sin(th1), np.sin(th2)
    co1, co2 = np.cos(th1), np.cos(th2)
    t1 = -w0 * w0 * s1 - kc * (s1 - s2_) * co1 - c1 * w1 - (mu * w0 * w0 * np.tanh(w1 / eps) + kap * abs(w1) * w1) \
        - (a / l1) * co1
    t2 = -r * w0 * w0 * s2_ - kc * (s2_ - s1) * co2 - c2 * w2 \
        - J2 * s2 * (mu * w0 * w0 * np.tanh(w2 / eps) + kap * abs(w2) * w2) - (a / l1) * r * co2
    return t1, t2 / J2


@njit(cache=True)
def rk4_sine(y0, P, X0, fd, dt, nsteps, dec, t0=0.0):
    nout = nsteps // dec + 1
    out = np.empty((nout, 4))
    y = y0.copy()
    k = 0
    out[0] = y
    om = 2 * np.pi * fd
    for i in range(nsteps):
        t = t0 + i * dt
        a1 = -om * om * X0 * np.sin(om * t)
        am = -om * om * X0 * np.sin(om * (t + dt / 2))
        a2 = -om * om * X0 * np.sin(om * (t + dt))
        k1a, k1b = _acc(y[0], y[1], y[2], y[3], a1, P)
        y2 = y + 0.5 * dt * np.array([y[2], y[3], k1a, k1b])
        k2a, k2b = _acc(y2[0], y2[1], y2[2], y2[3], am, P)
        y3 = y + 0.5 * dt * np.array([y2[2], y2[3], k2a, k2b])
        k3a, k3b = _acc(y3[0], y3[1], y3[2], y3[3], am, P)
        y4 = y + dt * np.array([y3[2], y3[3], k3a, k3b])
        k4a, k4b = _acc(y4[0], y4[1], y4[2], y4[3], a2, P)
        y = y + dt / 6 * np.array([y[2] + 2 * y2[2] + 2 * y3[2] + y4[2], y[3] + 2 * y2[3] + 2 * y3[3] + y4[3],
                                   k1a + 2 * k2a + 2 * k3a + k4a, k1b + 2 * k2b + 2 * k3b + k4b])
        if (i + 1) % dec == 0:
            k += 1
            out[k] = y
    return out


@njit(cache=True)
def heun_noise(y0, P, qa, Lw, dt, nsteps, dec, seed):
    np.random.seed(seed)
    nout = nsteps // dec + 1
    out = np.empty((nout, 4))
    y = y0.copy()
    out[0] = y
    k = 0
    sq = np.sqrt(dt)
    r = P[0]; l1 = P[8]; J2 = r * r
    for i in range(nsteps):
        za = np.random.randn() * np.sqrt(qa) * sq          # base-acceleration increment
        z1, z2 = np.random.randn() * sq, np.random.randn() * sq
        f1 = Lw[0, 0] * z1                                  # torque increments (per unit inertia of pendulum 1)
        f2 = Lw[1, 0] * z1 + Lw[1, 1] * z2
        # drift at y
        a1, a2 = _acc(y[0], y[1], y[2], y[3], 0.0, P)
        g1 = -(za / l1) * np.cos(y[0]) + f1
        g2 = (-(za / l1) * r * np.cos(y[1]) + f2) / J2
        yp = np.empty(4)
        yp[0] = y[0] + dt * y[2]; yp[1] = y[1] + dt * y[3]
        yp[2] = y[2] + dt * a1 + g1; yp[3] = y[3] + dt * a2 + g2
        b1, b2 = _acc(yp[0], yp[1], yp[2], yp[3], 0.0, P)
        h1 = -(za / l1) * np.cos(yp[0]) + f1
        h2 = (-(za / l1) * r * np.cos(yp[1]) + f2) / J2
        y[0] = y[0] + 0.5 * dt * (y[2] + yp[2]); y[1] = y[1] + 0.5 * dt * (y[3] + yp[3])
        y[2] = y[2] + 0.5 * dt * (a1 + b1) + 0.5 * (g1 + h1)
        y[3] = y[3] + 0.5 * dt * (a2 + b2) + 0.5 * (g2 + h2)
        if (i + 1) % dec == 0:
            k += 1
            out[k] = y
    return out


def params(r=0.9, kc=None, w0=None, c=(0.0, 0.0), mu=0.0, kap=0.0, eps=0.02, loss2=1.0):
    from model import KC, W0
    kc = KC if kc is None else kc; w0 = W0 if w0 is None else w0
    return np.array([r, kc, w0, c[0], c[1], mu, kap, eps, G0 / w0**2, loss2], float)
