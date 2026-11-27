"""Fig. GSVD: displacement and velocity point clouds share conjugate directions (smooth modes)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.linalg import eigh, eig
import plotprefs as pp
pp.apply_preferences(sizes=(10,9,8)); c=pp.MATLAB
M=np.diag([1.0,3.0]); K=np.array([[2.0,-1.2],[-1.2,2.5]])
w2,Phi=eigh(K,M); w=np.sqrt(w2)
t=np.linspace(0,400,40001); a=np.array([1.0,0.8]); th=np.array([0.3,1.7])
X=(np.cos(np.outer(t,w)+th)*a)@Phi.T; V=(-np.sin(np.outer(t,w)+th)*a*w)@Phi.T
Sx=X.T@X/len(t); Sv=V.T@V/len(t)
lam,Psi=eig(Sx,Sv); lam=lam.real; i=np.argsort(-lam); lam=lam[i]; Psi=Psi[:,i].real
W=np.linalg.inv(Psi).T; W=W/np.linalg.norm(W,axis=0)      # smooth modes (unit)
print("SOD omega:",1/np.sqrt(lam)," true:",w)
def ell(S,s=1.0):
    u=np.linspace(0,2*np.pi,400); L=np.linalg.cholesky(S); return s*(L@np.vstack([np.cos(u),np.sin(u)]))
def ext(S,d): return d/np.sqrt(d@np.linalg.solve(S,d))   # point of ellipse along direction d
cm=[c['blue'],c['orange']]
fig,ax=plt.subplots(1,3,figsize=(7.4,3.0))
for k,(S,P,ttl) in enumerate([(Sx,X,r'displacement cloud $\bm{x}(t)$'),(Sv,V,r'velocity cloud $\dot{\bm{x}}(t)$')]):
    A=ax[k]; A.plot(P[::15,0],P[::15,1],'-',lw=0.1,color=c['lightgray'],zorder=0,alpha=0.4)
    E=ell(S); A.plot(E[0],E[1],'k-',lw=1.1)
    R=np.max(np.abs(P))*1.05
    ev,U=np.linalg.eigh(S)
    for j in range(2): A.plot([-R*U[0,j],R*U[0,j]],[-R*U[1,j],R*U[1,j]],'--',color=c['gray'],lw=0.7)
    for j in range(2):
        A.plot([-R*W[0,j],R*W[0,j]],[-R*W[1,j],R*W[1,j]],'-',color=cm[j],lw=1.2,label=rf'$\bm{{\phi}}_{j+1}$')
        p=ext(S,W[:,j]); o=W[:,1-j]*0.6*np.linalg.norm(p)   # tangent at p is parallel to the other smooth mode
        A.plot([p[0]-2*o[0],p[0]+2*o[0]],[p[1]-2*o[1],p[1]+2*o[1]],'-.',color=cm[1-j],lw=0.6)
        A.plot(*p,'o',ms=3,color=cm[j])
    A.set_aspect('equal'); A.set_xlim(-R,R); A.set_ylim(-R,R); A.set_title(ttl)
    A.set_xlabel(r'$x_1$' if k==0 else r'$\dot x_1$'); A.set_ylabel(r'$x_2$' if k==0 else r'$\dot x_2$')
ax[0].plot([],[],'--',color=c['gray'],lw=0.7,label='POD axes')
A=ax[2]; E=ell(Sx); A.plot(E[0],E[1],'k-',lw=1.1,label=r'$\bm{\varSigma}_x$')
for j in range(2):
    Ev=ell(Sv,1/w[j]); A.plot(Ev[0],Ev[1],'-',color=cm[j],lw=1.0,label=rf'$\bm{{\varSigma}}_v/\omega_{j+1}^2$')
    p=ext(Sx,W[:,j]); A.plot([p[0],-p[0]],[p[1],-p[1]],'o',ms=3,color=cm[j])
    A.plot([-2*W[0,j],2*W[0,j]],[-2*W[1,j],2*W[1,j]],'-',color=cm[j],lw=0.5)
R=np.max(np.abs(E))*1.35; A.set_xlim(-R,R); A.set_ylim(-R,R); A.set_aspect('equal')
A.set_title(r'rescaled: contact along $\bm{\phi}_i$'); A.set_xlabel(r'$x_1$'); A.set_ylabel(r'$x_2$')
h0,l0=ax[0].get_legend_handles_labels(); h2,l2=A.get_legend_handles_labels()
fig.legend(h0+h2,l0+l2,frameon=False,fontsize=7,loc='lower center',ncol=6)   # outside the panels
for k,l in enumerate('abc'): ax[k].text(0.03,0.92,f'({l})',transform=ax[k].transAxes)
pp.latexify(fig); fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig('../figures/fig_gsvd.pdf')
