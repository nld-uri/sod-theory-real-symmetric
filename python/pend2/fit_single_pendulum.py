"""Measured 1-DOF pendulum fit, ODE overlay verification, and hardware windowed SOD.

Reads `4_5_Pendulum_Free_Decay.mat` (channel 6 = encoder angle in deg, FS = 2048 Hz,
equilibrium offset = median of final 3 s), reproduces the half-cycle backbone fit (f0, w0)
and Coulomb + quadratic loss fit (mu_c, kap_q) of `pend_reference/analyze_pendulum.py`, integrates
the fitted 1-DOF ODE from the first clean turning point of each long free-decay record to verify
time-series, envelope, and half-cycle frequency agreement, and benchmarks sliding 4-period
windowed SOD estimators (plain SG, boundary-corrected SG, central differences, lagged SG,
lagged CD, and linearly interpolated zero-crossings).

Data resolution order: $PEND_DATA or $PEND_RECORD (file or directory), ./data/4_5_Pendulum_Free_Decay.mat,
./4_5_Pendulum_Free_Decay.mat, ../data/4_5_Pendulum_Free_Decay.mat, ../../4_5_Pendulum_Free_Decay.mat,
or fallback ~/data/Pendulum Data 20261013/4_5_Pendulum_Free_Decay.mat.
Writes `out_single_pendulum.txt` and `single_pendulum_hw.npz`.
"""
import os
import h5py
import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import least_squares
from scipy.signal import savgol_filter
from scipy.special import ellipk

H = os.path.dirname(os.path.abspath(__file__))
MAT_NAME = "4_5_Pendulum_Free_Decay.mat"


def resolve_mat_path():
    """Locate 4_5_Pendulum_Free_Decay.mat from env, staged archive paths, or local data folder."""
    candidates = []
    for var in ("PEND_DATA", "PEND_RECORD"):
        env_p = os.environ.get(var)
        if env_p:
            candidates.append(env_p if os.path.isfile(env_p) else os.path.join(env_p, MAT_NAME))
    candidates.extend([
        os.path.join(H, "data", MAT_NAME),
        os.path.join(H, MAT_NAME),
        os.path.join(H, "..", "data", MAT_NAME),
        os.path.join(H, "..", "..", MAT_NAME),
        os.path.expanduser(os.path.join("~", "data", "Pendulum Data 20261013", MAT_NAME)),
    ])
    for p in candidates:
        if os.path.isfile(p):
            return os.path.abspath(p)
    raise FileNotFoundError(f"Could not find {MAT_NAME} in {candidates}")


MAT_PATH = resolve_mat_path()
FS = 2048.0
EPS_C = 0.02

OUT = open(os.path.join(H, "out_single_pendulum.txt"), "w")


def pr(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.write(s + "\n")
    OUT.flush()


def extract_halfcycles(a_deg):
    """Extract equilibrium offset, active bounds, linearly interpolated zero crossings, and parabolic extrema."""
    t = np.arange(a_deg.size) / FS
    eq = np.median(a_deg[-int(3 * FS):])
    x = a_deg - eq
    x0 = x[:int(0.5 * FS)].mean()
    i0 = int(np.argmax(np.abs(x - x0) > 0.5))
    ie = int(len(x) - 1 - np.argmax(np.abs(x[::-1]) > 0.5))
    xs = x[i0:ie + 1]
    ts = t[i0:ie + 1]
    pos = xs >= 0
    ch = np.where(pos[:-1] != pos[1:])[0]
    tz = ts[ch] - xs[ch] * (ts[ch + 1] - ts[ch]) / (xs[ch + 1] - xs[ch])
    ext, text = [], []
    bounds = np.r_[0, ch + 1, len(xs) - 1]
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        seg = xs[b0:b1 + 1]
        if len(seg) < 3:
            continue
        j = int(np.argmax(np.abs(seg)))
        if 0 < j < len(seg) - 1:
            y0, y1, y2 = seg[j - 1], seg[j], seg[j + 1]
            den = y0 - 2 * y1 + y2
            d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            ext.append(y1 - 0.25 * (y0 - y2) * d)
            text.append(ts[b0 + j] + d / FS)
        else:
            ext.append(seg[j])
            text.append(ts[b0 + j])
    return dict(
        eq=float(eq),
        x0=float(x0),
        i0=i0,
        ie=ie,
        t0=float(t[i0]),
        t1=float(t[ie]),
        t=t,
        x=x,
        tz=tz,
        ext=np.array(ext),
        text=np.array(text),
    )


def halfcycles_in_window(xw, tw):
    """Linearly interpolated zero crossings and parabolic extrema within a window."""
    pos = xw >= 0
    ch = np.where(pos[:-1] != pos[1:])[0]
    if len(ch) < 3:
        return np.array([]), np.array([]), np.array([])
    tz = tw[ch] - xw[ch] * (tw[ch + 1] - tw[ch]) / (xw[ch + 1] - xw[ch])
    pk = []
    for c0, c1 in zip(ch[:-1], ch[1:]):
        seg = xw[c0:c1 + 1]
        j = int(np.argmax(np.abs(seg)))
        if 0 < j < len(seg) - 1:
            y0, y1, y2 = seg[j - 1], seg[j], seg[j + 1]
            den = y0 - 2 * y1 + y2
            d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            pk.append(abs(y1 - 0.25 * (y0 - y2) * d))
        else:
            pk.append(float(np.max(np.abs(seg))))
    pk = np.array(pk)
    f_hc = 1.0 / (2.0 * np.diff(tz))
    return tz, pk, f_hc


def f_ideal(A_deg, f0):
    return f0 * np.pi / (2.0 * ellipk(np.sin(np.radians(A_deg) / 2.0) ** 2))


def sod_1d(q, v, fs, boundary=False, lag=0, cd_correct=False):
    """Single-coordinate windowed SOD frequency (rad/s), optional symmetric boundary correction and lag."""
    q = q - q.mean()
    v = v - v.mean()
    if lag == 0:
        sx = np.mean(q ** 2)
        sv = np.mean(v ** 2)
        if boundary:
            T = (len(q) - 1) / fs
            sv -= (q[-1] * v[-1] - q[0] * v[0]) / T
    else:
        q0, q1 = q[:-lag], q[lag:]
        v0, v1 = v[:-lag], v[lag:]
        sx = np.mean(q0 * q1)
        sv = np.mean(v0 * v1)
        if boundary:
            T = (len(q0) - 1) / fs
            sv -= 0.5 * ((q0[-1] * v1[-1] + v0[-1] * q1[-1]) - (q0[0] * v1[0] + v0[0] * q1[0])) / T
    if sx <= 0 or sv <= 0:
        return np.nan
    om = np.sqrt(sv / sx)
    if cd_correct:
        dt = 1.0 / fs
        arg = min(om * dt, 1.0)
        om = np.arcsin(arg) / dt
    return float(om)


def main():
    FD = {}
    with h5py.File(MAT_PATH, "r") as f:
        for k in sorted(f["data"].keys()):
            FD[k] = f["data"][k][6].astype(float)

    H_rec = {k: extract_halfcycles(FD[k]) for k in FD}
    disp_path = os.path.relpath(MAT_PATH, H) if MAT_PATH.startswith(H + os.sep) else MAT_PATH
    pr(f"Loaded {len(FD)} free-decay records from {disp_path} (FS = {FS:.1f} Hz)")

    # 1. Half-cycle table and backbone + dissipation fit (exact match to analyze_pendulum.py)
    A_list, f_list, dA_list = [], [], []
    for k, h in H_rec.items():
        ext, tz = h["ext"], h["tz"]
        if len(tz) < 3 or len(ext) < len(tz):
            continue
        Rr = np.abs(np.diff(ext))
        n = len(ext)
        for j in range(len(tz) - 1):
            kk = j + 1
            if kk >= n - 1:
                break
            T = tz[j + 1] - tz[j]
            A_list.append((Rr[kk - 1] + Rr[kk]) / 4.0)
            f_list.append(1.0 / (2.0 * T))
            dA_list.append((Rr[kk - 1] - Rr[kk]) / 2.0)
    hc_A = np.array(A_list)
    hc_f = np.array(f_list)
    hc_dA = np.array(dA_list)

    sel = (hc_A > 3.0) & (hc_A < 100.0)
    f0 = float(least_squares(lambda p: f_ideal(hc_A[sel], p[0]) - hc_f[sel], [1.6]).x[0])
    w0 = 2.0 * np.pi * f0
    rms_f_fit = float(np.sqrt(np.mean((f_ideal(hc_A[sel], f0) - hc_f[sel]) ** 2)))

    def I3(Ar):
        return 2.0 * quad(lambda th: 2.0 * w0 ** 2 * (np.cos(th) - np.cos(Ar)), 0.0, Ar, limit=200)[0]

    def I2(Ar):
        return 2.0 * quad(lambda th: np.sqrt(max(2.0 * w0 ** 2 * (np.cos(th) - np.cos(Ar)), 0.0)), 0.0, Ar, limit=200)[0]

    s2 = hc_A > 2.0
    Ar = np.radians(hc_A[s2])
    y = np.radians(hc_dA[s2])
    X1 = 2.0 * Ar / np.sin(Ar)
    X2 = np.array([2.0 * w0 * I2(a) / (w0 ** 2 * np.sin(a)) for a in Ar])
    X3 = np.array([I3(a) / (w0 ** 2 * np.sin(a)) for a in Ar])

    def lsq_fit(cols):
        M = np.column_stack(cols)
        c = np.linalg.lstsq(M, y, rcond=None)[0]
        r = y - M @ c
        return c, float(np.degrees(np.sqrt(np.mean(r ** 2))))

    cC, rC = lsq_fit([X1])
    cCV, rCV = lsq_fit([X1, X2])
    cCQ, rCQ = lsq_fit([X1, X3])
    mu_c, kap_q = float(cCQ[0]), float(cCQ[1])

    pr("\n[1] Backbone and dissipation fits (reproducing pend_reference/analyze_pendulum.py)")
    pr(f"  n_halfcycles = {len(hc_A)}, A range = [{hc_A.min():.4f}, {hc_A.max():.4f}] deg")
    pr(f"  f0 = {f0:.8f} Hz, w0 = {w0:.8f} rad/s (4-digit check: w0 = {w0:.3f} vs 9.894)")
    pr(f"  half-cycle backbone fit RMS residual (3 < A < 100 deg): {rms_f_fit:.6f} Hz")
    pr(f"  Coulomb only     : mu_c = {cC[0]:.8f} rad, dA RMS = {rC:.6f} deg")
    pr(f"  Coulomb + viscous: mu_c = {cCV[0]:.8f} rad, zeta = {cCV[1]:.8f}, dA RMS = {rCV:.6f} deg")
    pr(f"  Coulomb + quad   : mu_c = {mu_c:.8f} rad (vs 0.009347), kap_q = {kap_q:.8f} (vs 0.004519), dA RMS = {rCQ:.6f} deg")

    # 2. ODE overlay from first clean turning point (ext[1], 0) at text[1] for all long records
    def ode(t_val, st):
        th, om = st
        return [om, -w0 ** 2 * np.sin(th) - mu_c * w0 ** 2 * np.tanh(om / EPS_C) - kap_q * abs(om) * om]

    long_keys = [k for k in sorted(H_rec) if H_rec[k]["t1"] - H_rec[k]["t0"] >= 8.0]
    rep_key = "From82_35degCW"
    ode_stats = []
    rep_ode = {}

    pr(f"\n[2] 1-DOF ODE overlay across {len(long_keys)} long free-decay records (t1 - t0 >= 8 s)")
    pr(f"  ODE initial state: first free turning point (ext[1], 0) at t = text[1], eps_c = {EPS_C} rad/s")

    for k in long_keys:
        h = H_rec[k]
        t_start = h["text"][1]
        t_end = h["t1"]
        mask = (h["t"] >= t_start) & (h["t"] <= t_end)
        t_eval = h["t"][mask]
        x_meas = h["x"][mask]
        sol = solve_ivp(
            ode,
            (t_start, t_end),
            [np.radians(h["ext"][1]), 0.0],
            t_eval=t_eval,
            method="DOP853",
            rtol=1e-10,
            atol=1e-12,
        )
        x_sim = np.degrees(sol.y[0])
        tz_s, pk_s, f_sim = halfcycles_in_window(x_sim, t_eval)
        # Match simulated peaks against measured peaks starting at ext[2]
        n_pk = min(len(pk_s), len(h["ext"]) - 2)
        meas_pk = np.abs(h["ext"][2:2 + n_pk])
        sim_pk = pk_s[:n_pk]
        env_rms = float(np.sqrt(np.mean((sim_pk - meas_pk) ** 2)))
        sel5 = meas_pk >= 5.0
        env_rms_5 = float(np.sqrt(np.mean((sim_pk[sel5] - meas_pk[sel5]) ** 2)))

        # Match half-cycle frequencies starting at tz[1]
        f_meas_rec = 1.0 / (2.0 * np.diff(h["tz"][1:]))
        nf = min(len(f_sim), len(f_meas_rec))
        freq_rms = float(np.sqrt(np.mean((f_sim[:nf] - f_meas_rec[:nf]) ** 2)))
        # Half-cycle amplitudes corresponding to f_meas_rec[j] = 1/(2*(tz[j+2]-tz[j+1]))
        amp_hc_rec = np.abs(h["ext"][2:2 + nf])
        sel5_f = amp_hc_rec >= 5.0
        freq_rms_5 = float(np.sqrt(np.mean((f_sim[:nf][sel5_f] - f_meas_rec[:nf][sel5_f]) ** 2)))
        ts_rms = float(np.sqrt(np.mean((x_sim - x_meas) ** 2)))

        ode_stats.append((k, abs(h["ext"][1]), ts_rms, env_rms, env_rms_5, freq_rms, freq_rms_5))
        if k == rep_key:
            # Extract peak times for simulated curve for plotting
            pos_s = x_sim >= 0
            ch_s = np.where(pos_s[:-1] != pos_s[1:])[0]
            t_pk_s = []
            for c0, c1 in zip(ch_s[:-1], ch_s[1:]):
                seg = x_sim[c0:c1 + 1]
                j = int(np.argmax(np.abs(seg)))
                t_pk_s.append(t_eval[c0 + j])
            rep_ode = dict(
                t=t_eval - t_start,
                x_meas=x_meas,
                x_sim=x_sim,
                t_pk_meas=h["text"][2:2 + n_pk] - t_start,
                pk_meas=meas_pk,
                t_pk_sim=np.array(t_pk_s[:n_pk]) - t_start,
                pk_sim=sim_pk,
                t_f_meas=0.5 * (h["tz"][1:1 + nf] + h["tz"][2:2 + nf]) - t_start,
                f_meas=f_meas_rec[:nf],
                f_sim=f_sim[:nf],
                ts_rms=ts_rms,
                env_rms=env_rms,
                env_rms_5=env_rms_5,
                freq_rms=freq_rms,
                freq_rms_5=freq_rms_5,
            )

    arr_ode = np.array([[r[1], r[2], r[3], r[4], r[5], r[6]] for r in ode_stats])
    pr(f"  Representative record {rep_key} (ext[1] = {H_rec[rep_key]['ext'][1]:.2f} deg):")
    pr(f"    time-series RMS = {rep_ode['ts_rms']:.3f} deg")
    pr(f"    envelope RMS    = {rep_ode['env_rms']:.3f} deg (all), {rep_ode['env_rms_5']:.3f} deg (A >= 5 deg)")
    pr(f"    freq RMS        = {rep_ode['freq_rms']:.4f} Hz (all), {rep_ode['freq_rms_5']:.4f} Hz (A >= 5 deg)")
    pr(f"  Pooled across {len(long_keys)} long records (median [min, max]):")
    for idx, lbl, unit in [
        (1, "time-series RMS", "deg"),
        (2, "envelope RMS (all)", "deg"),
        (3, "envelope RMS (A >= 5 deg)", "deg"),
        (4, "freq RMS (all)", "Hz"),
        (5, "freq RMS (A >= 5 deg)", "Hz"),
    ]:
        v = arr_ode[:, idx]
        pr(f"    {lbl:26s}: {np.median(v):.4f} [{v.min():.4f}, {v.max():.4f}] {unit}")

    # 3. Sliding 4-period windowed SOD on measured hardware records
    n_win = int(round(4.0 * 2.0 * np.pi / w0 * FS))
    step = n_win // 2
    bb_A = np.linspace(1.0, 96.0, 400)
    bb_f = f_ideal(bb_A, f0)

    est_names = [
        "sg_plain", "sg_bnd",
        "cd_plain", "cd_bnd",
        "sg_l32_plain", "sg_l32_bnd",
        "sg_l64_plain", "sg_l64_bnd",
        "cd_l3_plain", "cd_l3_bnd",
        "zc",
    ]

    def run_windows(rec_keys):
        rows = {name: [] for name in est_names}
        meta = []  # amp_rms, Astar, f_id, f_meas_w
        for k in rec_keys:
            h = H_rec[k]
            th = np.radians(h["x"])
            v_sg = savgol_filter(th, 61, 3, deriv=1, delta=1.0 / FS)
            v_cd = np.zeros_like(th)
            v_cd[1:-1] = (th[2:] - th[:-2]) / (2.0 / FS)
            # Start at first free turning point (text[1]) to avoid the hand-release transient kink
            s_start = int(round(h["text"][1] * FS))
            s_end = h["ie"]
            for s0 in range(s_start, s_end - n_win, step):
                xw = h["x"][s0:s0 + n_win]
                tw = h["t"][s0:s0 + n_win]
                tz, pk, f_hc_w = halfcycles_in_window(xw, tw)
                if len(pk) < 3:
                    continue
                amp_rms = float(np.sqrt(np.mean(pk ** 2)))
                if amp_rms < 5.0:
                    continue
                fk = f_ideal(pk, f0)
                f_id = float(np.sqrt(np.sum(fk ** 2 * pk ** 2) / np.sum(pk ** 2)))
                f_meas_w = float(np.sqrt(np.sum(f_hc_w ** 2 * pk ** 2) / np.sum(pk ** 2)))
                Astar = float(np.interp(-f_id, -bb_f, bb_A))
                meta.append([amp_rms, Astar, f_id, f_meas_w])

                qw = th[s0:s0 + n_win]
                vsg_w = v_sg[s0:s0 + n_win]
                vcd_w = v_cd[s0:s0 + n_win]

                rows["sg_plain"].append(sod_1d(qw, vsg_w, FS, False, 0) / (2.0 * np.pi))
                rows["sg_bnd"].append(sod_1d(qw, vsg_w, FS, True, 0) / (2.0 * np.pi))
                rows["cd_plain"].append(sod_1d(qw, vcd_w, FS, False, 0, cd_correct=True) / (2.0 * np.pi))
                rows["cd_bnd"].append(sod_1d(qw, vcd_w, FS, True, 0, cd_correct=True) / (2.0 * np.pi))
                rows["sg_l32_plain"].append(sod_1d(qw, vsg_w, FS, False, 32) / (2.0 * np.pi))
                rows["sg_l32_bnd"].append(sod_1d(qw, vsg_w, FS, True, 32) / (2.0 * np.pi))
                rows["sg_l64_plain"].append(sod_1d(qw, vsg_w, FS, False, 64) / (2.0 * np.pi))
                rows["sg_l64_bnd"].append(sod_1d(qw, vsg_w, FS, True, 64) / (2.0 * np.pi))
                rows["cd_l3_plain"].append(sod_1d(qw, vcd_w, FS, False, 3, cd_correct=True) / (2.0 * np.pi))
                rows["cd_l3_bnd"].append(sod_1d(qw, vcd_w, FS, True, 3, cd_correct=True) / (2.0 * np.pi))
                rows["zc"].append(1.0 / (2.0 * float(np.mean(np.diff(tz)))))
        return np.array(meta), {name: np.array(v) for name, v in rows.items()}

    rep_meta, rep_vals = run_windows([rep_key])
    pool_meta, pool_vals = run_windows(long_keys)

    pr(f"\n[3] Sliding 4-period windowed SOD (n = {n_win} samples = {n_win/FS:.3f} s, 50% overlap, RMS A >= 5 deg)")
    pr(f"  L=32 -> w0*tau = {w0 * 32 / FS:.4f} rad; L=64 -> w0*tau = {w0 * 64 / FS:.4f} rad (< pi/2 = {np.pi/2:.4f})")

    for scope, meta, vals in [
        (f"Representative record {rep_key} ({len(rep_meta)} windows)", rep_meta, rep_vals),
        (f"Pooled across {len(long_keys)} long records ({len(pool_meta)} windows)", pool_meta, pool_vals),
    ]:
        pr(f"\n  {scope}:")
        pr(f"  {'estimator':14s} | {'vs ideal med':>12s} {'vs ideal max|.|':>15s} | {'vs meas med':>11s} {'vs meas max|.|':>14s}")
        f_id = meta[:, 2]
        f_meas_w = meta[:, 3]
        for name in est_names:
            e_id = vals[name] / f_id - 1.0
            e_ms = vals[name] / f_meas_w - 1.0
            pr(f"  {name:14s} | {np.nanmedian(e_id):+12.2e} {np.nanmax(np.abs(e_id)):15.2e} | "
               f"{np.nanmedian(e_ms):+11.2e} {np.nanmax(np.abs(e_ms)):14.2e}")

    save_dict = dict(
        f0=f0,
        w0=w0,
        mu_c=mu_c,
        kap_q=kap_q,
        eps_c=EPS_C,
        rms_f_fit=rms_f_fit,
        rms_dA_fit=rCQ,
        hc_A=hc_A,
        hc_f=hc_f,
        hc_dA=hc_dA,
        bb_A_deg=bb_A,
        bb_f_Hz=bb_f,
        long_rec_names=np.array(long_keys),
        long_rec_stats=arr_ode,
        rep_name=rep_key,
        rep_meta=rep_meta,
        pool_meta=pool_meta,
    )
    for k, v in rep_ode.items():
        save_dict[f"rep_ode_{k}"] = v
    for name in est_names:
        save_dict[f"rep_{name}"] = rep_vals[name]
        save_dict[f"pool_{name}"] = pool_vals[name]

    np.savez(os.path.join(H, "single_pendulum_hw.npz"), **save_dict)
    OUT.close()


if __name__ == "__main__":
    main()
