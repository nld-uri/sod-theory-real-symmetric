"""Fig. (SOD-theory): bias formulas vs exact SOD errors. (a) first-order virial formula on windows (t4);
   (b) Proposition 2 under white noise (t7); (c) circulation-index proxy (t7). Data: figdata_A.npz."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import plotprefs as pp
pp.apply_preferences(sizes=(10,9,8)); c=pp.MATLAB
D=np.load('figdata_A.npz'); t4=D['t4']; t7=D['t7']
fig,ax=plt.subplots(1,3,figsize=(7.6,3.5))
A=ax[0]; mk={1:'o',3:'s',10:'^'}
for ci,col,lab in [(1,c['orange'],r'$\zeta=0.05$'),(0,c['blue'],'undamped')]:
    for L in [1,3,10]:
        m=(t4[:,0]==ci)&(t4[:,1]==L)
        A.loglog(abs(t4[m,3]),abs(t4[m,2]),mk[L],ms=2.5,mfc='none' if ci==0 else col,color=col,alpha=0.7,
                 label=(rf'{lab}, $T_{{\mathrm{{w}}}}={L}T_1$'))
lim=[1e-8,1]; A.plot(lim,lim,'k-',lw=0.8); A.set_xlim(lim); A.set_ylim(lim)
A.set_xlabel(r'$|\delta_i/2|$'); A.set_ylabel(r'$|\hat\omega_i/\omega_i-1|$'); A.legend(frameon=False,fontsize=6,loc='upper center',bbox_to_anchor=(0.5,-0.22),ncol=2)
B=ax[1]
for k,col,lab in [(0,c['blue'],'classical, Prop. 2(a)'),(1,c['orange'],'non-classical, Prop. 2(b)')]:
    m=t7[:,0]==k; B.loglog(abs(t7[m,2]),abs(t7[m,1]),'o',ms=2.2,color=col,alpha=0.6,label=lab)
lim=[1e-12,1]; B.plot(lim,lim,'k-',lw=0.8); B.set_xlim(lim); B.set_ylim(lim)
B.set_xlabel('predicted bias'); B.set_ylabel('exact SOD bias'); B.legend(frameon=False,fontsize=6.5,loc='upper center',bbox_to_anchor=(0.5,-0.22),ncol=1)
Cx=ax[2]
for k,col,lab in [(0,c['blue'],'classical'),(1,c['orange'],'non-classical')]:
    m=t7[:,0]==k; e=np.array([abs(t7[m][i:i+3,1]).max() for i in range(0,m.sum(),3)]); kz=(t7[m,3]*t7[m,4])[::3]
    Cx.loglog(kz,e,'o',ms=2.2,color=col,alpha=0.6,label=lab)
xx=np.geomspace(1e-5,1,50); Cx.plot(xx,xx,'k-',lw=0.8,label=r'$\kappa\zeta_{\max}$'); Cx.plot(xx,1.3*xx**2,'k--',lw=0.8,label=r'$1.3(\kappa\zeta_{\max})^2$')
Cx.set_xlabel(r'$\kappa\,\zeta_{\max}$'); Cx.set_ylabel('worst-mode SOD bias'); Cx.legend(frameon=False,fontsize=6.5,loc='upper center',bbox_to_anchor=(0.5,-0.22),ncol=2)
Cx.set_xlim(1e-5,1); Cx.set_ylim(1e-12,1)
for k,l in enumerate('abc'): ax[k].text(*([0.88,0.06] if k==1 else [0.05,0.92]),f'({l})',transform=ax[k].transAxes)
pp.latexify(fig); fig.tight_layout(); fig.savefig('../figures/fig_bias.pdf')
