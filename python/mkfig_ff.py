"""Fig. (SOD-theory): reproduction of the Farooq & Feeny (2008) damping trend with exact covariances.
   8-DOF chain, C = cM, white noise at mass 1. Data: figdata_A.npz['t6'] (from figdata_A.py)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import plotprefs as pp
pp.apply_preferences(sizes=(10,9,8)); c=pp.MATLAB
t6=np.load('figdata_A.npz')['t6']
fig,ax=plt.subplots(1,2,figsize=(6.6,3.3))
A=ax[0]; A.plot(t6[:,0],t6[:,1],'-',color=c['blue'],lw=1.4,label='SOD (exact covariances)')
A.plot(0.8,0.92,'s',color=c['orange'],ms=5,label=r'reported: $\approx8\,\%$ at $\zeta_1=0.8$')
A.axhline(1,color='k',lw=0.6); A.set_xlabel(r'$\zeta_1$'); A.set_ylabel(r'$\hat\omega_1/\omega_1$'); A.set_ylim(0.88,1.01)
A.legend(frameon=False,fontsize=7,loc='upper center',bbox_to_anchor=(0.5,-0.2),ncol=1)
B=ax[1]; B.semilogy(t6[:,0],t6[:,2],'-',color=c['darkgreen'],lw=1.4,label=r'after removing $c\bm{S}$ (max over 8 modes)')
B.set_xlabel(r'$\zeta_1$'); B.set_ylabel(r'$|\hat\omega_i/\omega_i-1|$'); B.set_ylim(1e-15,1e-1)
Bt=B.twinx(); Bt.plot(t6[:,0],t6[:,3],'--',color=c['blue'],lw=1.2,label=r'circulation index $\kappa$'); Bt.set_ylabel(r'$\kappa$'); Bt.set_ylim(0,1.05)
h1,l1=B.get_legend_handles_labels(); h2,l2=Bt.get_legend_handles_labels(); B.legend(h1+h2,l1+l2,frameon=False,fontsize=7,loc='upper center',bbox_to_anchor=(0.5,-0.2),ncol=1)
for k,l in enumerate('ab'): ax[k].text(*([0.9,0.06] if k==0 else [0.05,0.9]),f'({l})',transform=ax[k].transAxes)
pp.latexify(fig); fig.tight_layout(); fig.savefig('../figures/fig_ff.pdf')
