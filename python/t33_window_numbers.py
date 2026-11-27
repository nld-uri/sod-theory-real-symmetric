"""Numbers quoted in the window section that come from figdata_A.npz['t3'] (Fig. 6): log-log slopes of the median
worst-mode error against window length for SOD and the symmetric correction, and the shortest window beyond which
no symmetric correction lost positive definiteness. Columns of t3: L/T1, SOD, symmetric, non-symmetric, frac not PD."""
import numpy as np
t3 = np.load('figdata_A.npz')['t3']
L, e0, e1, e2, f = t3.T
print('rows:', len(L), ' L from', L.min(), 'to', L.max())
for lab, e in (('SOD', e0), ('symmetric correction', e1)):
    ok = np.isfinite(e) & (e > 0)
    print(f'{lab}: log-log slope {np.polyfit(np.log(L[ok]), np.log(e[ok]), 1)[0]:.2f}')
last_bad = L[f > 0].max() if (f > 0).any() else None
first_clean = L[L > last_bad].min() if last_bad is not None else L.min()
print(f'largest window with any non-PD case: {last_bad:.3f} T1 (fraction {f[L == last_bad][0]:.2f}); '
      f'all windows from {first_clean:.3f} T1 on are PD')
print(np.c_[L, f])
