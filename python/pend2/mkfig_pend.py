"""Figures of the coupled-pendulum section of SOD-theory (r = 0.9). Data: p1.npz, p3.npz, p4.npz (this folder).
fig_pend_random.pdf : (a) light-damping law, worst-mode SOD error against zb; (b) base forcing against length ratio r.
fig_pend_decay.pdf  : (a) NNM backbones and windowed SOD on released decays; (b) relative error, plain and corrected.
fig_pend_sweep.pdf  : (a) forced response of pendulum 1, 3-6 mm, up and down sweeps, with the NNM1 backbone;
                      (b) configuration SOD frequencies over the drive frequency, 4 mm up sweep."""
import os, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..'))
import plotprefs as pp
pp.apply_preferences(sizes=(10, 9, 8)); c = pp.MATLAB
FIG = os.path.join(H, '..', '..', 'figures')
lab = lambda a, s, xy=(0.04, 0.9): a.text(*xy, f'({s})', transform=a.transAxes)

# ---------- random excitation
d = np.load(os.path.join(H, 'p1.npz'))
zbs, law = d['zbs'], dict(zip(d['law_keys'], d['law']))
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.7))
A = ax[0]
A.loglog(zbs, law['base_0.0'], '-', color=c['blue'], lw=1.4, label=r'base, classical ($\gamma=0$)')
A.loglog(zbs, law['base_0.5'], '-', color=c['orange'], lw=1.4, label=r'base, $\gamma=0.5$')
A.loglog(zbs, law['iso_0.5'], '--', color=c['darkgreen'], lw=1.2, label=r'equal torques, $\gamma=0.5$')
z = np.array([1e-4, 1e-2])
A.loglog(z, 0.6 * law['base_0.0'][0] * (z / zbs[0])**4, ':', color='k', lw=0.8)
A.loglog(z, 1.6 * law['base_0.5'][0] * (z / zbs[0])**2, ':', color='k', lw=0.8)
A.text(4e-3, 4e-9, r'$\propto\zeta_{\mathrm b}^4$'); A.text(1.3e-4, 1e-4, r'$\propto\zeta_{\mathrm b}^2$')
A.set_xlabel(r'$\zeta_{\mathrm b}$'); A.set_ylabel(r'$\max_i|\hat\omega_i/\omega_i-1|$')
A.legend(frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2)); lab(A, 'a')
A.set_ylim(1e-14, 1)
D = d['design']   # r, f1, f2, err1, err2, kappa, F22/F11
B = ax[1]
B.semilogy(D[:, 0], np.abs(D[:, 4]), 'o-', color=c['orange'], lw=1.4, ms=3.5, label=r'$|\hat\omega_2/\omega_2-1|$')
B.semilogy(D[:, 0], np.abs(D[:, 3]), 's-', color=c['blue'], lw=1.4, ms=3.5, label=r'$|\hat\omega_1/\omega_1-1|$')
B.semilogy(D[1:, 0], D[1:, 6], '^--', color=c['gray'], lw=1.0, ms=3.5, label=r'modal forcing ratio $F_{22}/F_{11}$')
B.axvline(0.9, color='k', lw=0.6)
B.set_xlabel(r'length ratio $r=l_2/l_1$'); B.set_xlim(1.01, 0.74)
B.legend(frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2)); lab(B, 'b', (0.04, 0.9))
pp.latexify(fig); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_pend_random.pdf'))

# ---------- free decays
d = np.load(os.path.join(H, 'p3.npz'))
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.7))
A, B = ax
for m, col in ((1, c['blue']), (2, c['orange'])):
    a1, om = np.degrees(d[f'bb{m}_a1']), d[f'bb{m}_omega'] / 2 / np.pi
    A.plot(a1, om, '-', color=col, lw=1.4, label=f'NNM{m} backbone')
    R = d[f'nnm{m}_eq_exact']
    keep = R[:, 0] >= 5                     # windows used in the statistics (RMS amplitude >= 5 deg)
    x, ref = R[:, 8], R[:, 7] / 2 / np.pi   # equivalent peak amplitude, weighted backbone reference (Hz)
    for sel, cc in ((keep, col), (~keep, c['gray'])):
        A.plot(x[sel], ref[sel] * (1 + R[sel, 1]), 'x', color=cc, ms=4, mew=0.8)
        A.plot(x[sel], ref[sel] * (1 + R[sel, 2]), 'o', color=cc, ms=3.5, mfc='none', mew=0.8)
    for kin, ls in (('exact', '-'), ('encoder', '--')):
        R = d[f'nnm{m}_eq_{kin}']
        B.semilogy(R[:, 8], np.abs(R[:, 2]), ls, color=col, lw=1.2, marker='o', ms=3, mfc='none',
                   label=f'NNM{m}, corrected' + (', encoder' if kin == 'encoder' else ''))
    R = d[f'nnm{m}_eq_exact']
    B.semilogy(R[:, 8], np.abs(R[:, 1]), ':', color=col, lw=1.0, marker='x', ms=3.5, label=f'NNM{m}, plain')
xs = max(np.max(d[f'nnm{m}_eq_exact'][d[f'nnm{m}_eq_exact'][:, 0] < 5, 8], initial=0) for m in (1, 2))
B.axvspan(0, xs + 0.3, color=c['lightgray'], alpha=0.5, lw=0)
A.plot([], [], 'kx', ms=4, label='windowed SOD, plain'); A.plot([], [], 'ko', ms=3.5, mfc='none', label='boundary corrected')
A.set_xlabel(r'peak amplitude of $\theta_1$ (deg)'); A.set_ylabel('frequency (Hz)'); A.set_xlim(0, 92)
A.legend(frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2); lab(A, 'a', (0.9, 0.92))
B.set_xlabel(r'equivalent peak amplitude of $\theta_1$ (deg)'); B.set_ylabel(r'$|\hat\omega/\bar\omega-1|$')
B.legend(frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2); B.set_ylim(1e-5, 3)
lab(B, 'b', (0.9, 0.92))
pp.latexify(fig); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_pend_decay.pdf'))

# ---------- sweeps
d4 = np.load(os.path.join(H, 'p4.npz'))
fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.7))
A, B = ax
cols = {3: c['blue'], 4: c['orange'], 5: c['darkgreen'], 6: c['plum']}
for X0, col in cols.items():
    u, dn = d4[f'X{X0}mm_up'], d4[f'X{X0}mm_down']
    A.plot(u[:, 0], u[:, 1], '-', color=col, lw=1.1, label=rf'{X0}\,mm')
    A.plot(dn[:, 0], dn[:, 1], '--', color=col, lw=1.1)
A.plot(d['bb1_omega'] / 2 / np.pi, np.degrees(d['bb1_a1']), '-', color='k', lw=0.8, label='NNM1 backbone')
A.plot([], [], 'k-', lw=1.1, label='up'); A.plot([], [], 'k--', lw=1.1, label='down')
A.set_xlabel('drive frequency (Hz)'); A.set_ylabel(r'first-harmonic amplitude of $\theta_1$ (deg)')
A.set_xlim(1.0, 2.2); A.set_ylim(0, 125)
A.legend(frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3); lab(A, 'a', (0.9, 0.9))
u = d4['X4mm_up']
B.semilogy(u[:, 0], u[:, 8], '-', color=c['gray'], lw=1.5, label=r'harmonic content of $\theta_1$')
B.semilogy(u[:, 0], np.abs(u[:, 5]), 'o', color=c['blue'], ms=3, mfc='none', label='smoothest SOD frequency')
B.semilogy(u[:, 0], np.abs(u[:, 6]), 's', color=c['orange'], ms=3, mfc='none', label='second SOD frequency')
B.set_xlabel('drive frequency (Hz)'); B.set_ylabel(r'$|\hat\omega_i/\omega_{\mathrm{dr}}-1|$')
B.legend(frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.2)); lab(B, 'b', (0.9, 0.9)); B.set_ylim(1e-6, 10)
pp.latexify(fig); fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_pend_sweep.pdf'))
print('ok')
