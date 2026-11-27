"""Fig. boundary term: a partial arc makes the (x, xdot/omega) cloud anisotropic; [x xdot]/T restores exactness."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import plotprefs as pp
pp.apply_preferences(sizes=(10,9,8)); c=pp.MATLAB
fig,ax=plt.subplots(1,2,figsize=(6.6,3.4),gridspec_kw=dict(width_ratios=[1,1.5]))
A=ax[0]; u=np.linspace(0,2*np.pi,400); A.plot(np.cos(u),np.sin(u),'-',color=c['lightgray'],lw=1)
th0,L=0.35,0.3*2*np.pi; t=np.linspace(0,L,400); x=np.cos(t+th0); y=-np.sin(t+th0)   # y = xdot/omega
A.plot(x,y,'-',color=c['blue'],lw=2.2,label='window arc')
S=np.cov(np.vstack([x,y]),bias=True)+np.outer([x.mean(),y.mean()],[x.mean(),y.mean()])   # raw second moments
ev,U=np.linalg.eigh(S); E=U@np.diag(np.sqrt(ev))@np.vstack([np.cos(u),np.sin(u)])
A.plot(E[0],E[1],'-',color=c['orange'],lw=1.1,label='second-moment ellipse')
A.plot([x[0],x[-1]],[y[0],y[-1]],'o',color='k',ms=3.5); A.text(x[0]-0.3,y[0]+0.20,'start',fontsize=7,va='top'); A.text(x[-1]-0.10,y[-1]-0.10,'end',fontsize=7,ha='right',va='top')
A.set_aspect('equal'); A.set_xlim(-1.25,1.25); A.set_ylim(-1.25,1.25)
A.set_xlabel(r'$x$'); A.set_ylabel(r'$\dot x/\omega$'); A.legend(frameon=False,fontsize=7,loc='upper center',bbox_to_anchor=(0.5,-0.22),ncol=1)
r=S[0,0]/S[1,1]; A.set_title(rf'$\langle x^2\rangle/\langle \dot x^2/\omega^2\rangle={r:.2f}$',fontsize=8)
B=ax[1]; Ls=np.linspace(0.1,5,300); ths=np.linspace(0,np.pi,60)
def est(Lf,th):
    t=np.linspace(0,Lf*2*np.pi,2001); x=np.cos(t+th); v=-np.sin(t+th); T=t[-1]
    Sx=np.trapezoid(x*x,t)/T; Sv=np.trapezoid(v*v,t)/T; Bd=(x[-1]*v[-1]-x[0]*v[0])/T
    return np.sqrt(Sv/Sx), np.sqrt((Sv-Bd)/Sx)
R=np.array([[est(Lf,th) for th in ths] for Lf in Ls])
B.fill_between(Ls,R[:,:,0].min(1),R[:,:,0].max(1),color=c['blue'],alpha=0.25,lw=0,label='SOD (all start phases)')
B.plot(Ls,R[:,0,0],'-',color=c['blue'],lw=0.8,label=r'SOD, start phase $0$')
B.plot(Ls,R[:,:,1].max(1),'-',color=c['orange'],lw=1.6,label='scalar boundary correction (1 DOF)')
B.set_xlabel(r'window length $T_{\mathrm{w}}/T_1$'); B.set_ylabel(r'$\hat\omega/\omega$'); B.set_ylim(0,2.5); B.set_xlim(0,5)
B.legend(frameon=False,fontsize=7,loc='upper center',bbox_to_anchor=(0.5,-0.22),ncol=2)
print("max corrected error:",np.max(abs(R[:,:,1]-1)))
for k,l in enumerate('ab'): ax[k].text(0.89 if k==0 else 0.92,0.92,f'({l})',transform=ax[k].transAxes)
pp.latexify(fig); fig.tight_layout(); fig.savefig('../figures/fig_boundary.pdf')
