"""Round-3 item S6: Savitzky--Golay velocity tuned to the band, for the noise table (Table 2) and Fig. 7.
Window choice: cubic SG, half-width M = round((4 spp/KC + 4.6)/3.2), KC = 6, window 2M+1 (29 at 60 spp, 67 at 150 spp).
This expression was meant as Schafer's cutoff approximation with f_c = KC f_max, but that approximation is normalized
to the Nyquist frequency, not to the sampling rate (finding of the round-4 check), so KC is only a label here.
The script therefore MEASURES the -3 dB cutoff of each window's smoothing filter (FFT of the SG smoothing
coefficients) and reports it as a multiple of the highest modal frequency f_max; that measured multiple is what the
paper states. The sensitivity block prints KC = 2, 3, 4, 6, 8 with their measured cutoffs.
Records: identical to figdata_noise.py part A (same generator, seed 11, same draw order); the untuned SG column
(window 11) is recomputed as a check against figdata_noise.npz.
Writes out_t36.txt and figdata_noise_sgt.npz (columns: spp, noise, SG11, SG tuned, window)."""
import numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.signal import savgol_filter
from scipy.linalg import eigh
from t9_noise_sampling import trajectory, C, w, n, T1
from common import ee_state
OUT = open('out_t36.txt', 'w')
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n')

def sg_cut(win, spp, order=3, nfft=1 << 16):
    from scipy.signal import savgol_coeffs
    h = savgol_coeffs(win, order)
    H = np.abs(np.fft.rfft(h, nfft)); f = np.arange(len(H)) / nfft          # cycles per sample
    k = np.argmax(H < 1 / np.sqrt(2))
    return f[k] * spp                                                      # cutoff / f_max  (f_max dt = 1/spp)


def sg_err(x, dt, win):
    xc = x[1:-1]; N = len(xc)
    vs = savgol_filter(x, win, 3, deriv=1, delta=dt, axis=0)[1:-1]
    return np.max(np.abs(np.sqrt(np.sort(eigh(vs.T @ vs / N, xc.T @ xc / N, eigvals_only=True))) / w - 1))

KC = 6.0
rng = np.random.default_rng(11)
lev = np.r_[0, np.geomspace(1e-4, 1e-1, 10)]
ref = np.load('figdata_noise.npz')['A']
rows = []
pr(f'{"spp":>4s} {"noise":>8s} {"SG11":>9s} {"SG11 ref":>9s} {"SG tuned":>9s} {"window":>6s}')
for spp in [60, 150]:
    dt = (2 * np.pi / w[-1]) / spp
    M = int(round((4 * spp / KC + 4.6) / 3.2)); win = 2 * M + 1
    for nl in lev:
        E = []
        for r in range(30):
            z0 = ee_state(rng); t = np.arange(0, 3 * T1, dt); x, _, _ = trajectory(C, z0, t)
            xn = x + nl * x.std(0) * rng.standard_normal(x.shape)
            E.append([sg_err(xn, dt, 11), sg_err(xn, dt, win)])
        E = np.median(np.array(E), 0)
        rr = ref[(ref[:, 0] == spp) & np.isclose(ref[:, 1], nl)][0, 3]
        rows.append([spp, nl, E[0], E[1], win])
        pr(f'{spp:4d} {nl:8.1e} {E[0]:9.2e} {rr:9.2e} {E[1]:9.2e} {win:6d}')
    pr(f'   spp {spp}: window {win}, measured -3 dB cutoff of the smoothing filter = {sg_cut(win, spp):.2f} f_max')
np.savez('figdata_noise_sgt.npz', A=np.array(rows))
pr('\nSensitivity to the cutoff multiple KC (same records as above, noise 0, 1%, 4.6%; median worst-mode error)')
rng = np.random.default_rng(11)
recs = {}
for spp in [60, 150]:
    dt = (2 * np.pi / w[-1]) / spp
    for nl in lev:
        for r in range(30):
            z0 = ee_state(rng); t = np.arange(0, 3 * T1, dt); x, _, _ = trajectory(C, z0, t)
            xn = x + nl * x.std(0) * rng.standard_normal(x.shape)
            if nl == 0 or np.isclose(nl, 1e-2) or np.isclose(nl, lev[9]): recs.setdefault((spp, round(nl, 4)), []).append(xn)
for spp in [60, 150]:
    dt = (2 * np.pi / w[-1]) / spp
    for kc in [2, 3, 4, 6, 8]:
        win = 2 * int(round((4 * spp / kc + 4.6) / 3.2)) + 1
        e = [np.median([sg_err(xn, dt, win) for xn in recs[(spp, round(nl, 4))]]) for nl in (0.0, 1e-2, lev[9])]
        pr(f'spp {spp:3d} KC {kc}: window {win:3d} (cutoff {sg_cut(win, spp):.2f} f_max); error {e[0]:.2e} {e[1]:.2e} {e[2]:.2e}')
OUT.close()
