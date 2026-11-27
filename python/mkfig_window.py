"""Fig. (SOD-theory): finite-window bias vs window length (undamped 3-DOF, 20 ICs per point).
   SOD, symmetric boundary correction (Eq. symcorr), exact non-symmetric reference; fraction of
   non-positive-definite symmetric corrections. Data: figdata_A.npz['t3']."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import plotprefs as pp
pp.apply_preferences(sizes=(10,9,8)); c=pp.MATLAB
t3=np.load('figdata_A.npz')['t3']; L=t3[:,0]
fig,ax=plt.subplots(1,1,figsize=(4.4,2.9))
ax.loglog(L,t3[:,1],'o-',color=c['blue'],ms=3.5,lw=1.2,label='SOD')
ax.loglog(L,t3[:,2],'s-',color=c['orange'],ms=3.5,lw=1.2,label='symmetric correction')
ax.loglog(L,t3[:,3],'--',color=c['gray'],lw=1.0,label='non-symmetric reference (not SOD)')
ax.set_xlabel(r'window length $T_{\mathrm{w}}/T_1$'); ax.set_ylabel('median worst-mode error'); ax.set_ylim(1e-8,2)
ax2=ax.twinx(); ax2.bar(L,t3[:,4],width=0.18*L,color=c['darkgreen'],alpha=0.35,label='fraction not positive definite')
ax2.set_ylim(0,1.6); ax2.set_ylabel('fraction not positive definite',color=c['darkgreen']); ax2.tick_params(axis='y',colors=c['darkgreen'])
h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels(); ax.legend(h1+h2,l1+l2,frameon=False,fontsize=7,loc='center right')
pp.latexify(fig); fig.tight_layout(); fig.savefig('../figures/fig_window.pdf')
print(t3)
