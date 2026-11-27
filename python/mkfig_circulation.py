"""Fig. circulation: real mode = line (S=0); complex mode = swept ellipse (S rank 2 in span(Re phi, Im phi))."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.linalg import eig
import plotprefs as pp
pp.apply_preferences(sizes=(10,9,8)); c=pp.MATLAB
def orbit(M,K,C,t,mode=0):
    n=len(M); Mi=np.linalg.inv(M); A=np.block([[np.zeros((n,n)),np.eye(n)],[-Mi@K,-Mi@C]])
    s,V=eig(A); k=[i for i in np.argsort(abs(s)) if s[i].imag>0][mode]
    X=(np.exp(s[k]*t)[:,None]*V[:n,k][None,:]).real; return X,V[:n,k],s[k]
M2=np.eye(2); K2=np.array([[2.,-0.25],[-0.25,2.3]]); t=np.linspace(0,14,4001)
fig=plt.figure(figsize=(8.2,2.9))
ax1=fig.add_subplot(1,3,1); ax2=fig.add_subplot(1,3,2); ax3=fig.add_subplot(1,3,3,projection='3d')
X,phi,s=orbit(M2,K2,0.05*K2,t)
ax1.plot(X[:,0],X[:,1],'-',color=c['blue'],lw=1.2); ax1.set_title(r'classical: $\bm{S}=\mathbf{0}$')
X,phi,s=orbit(M2,K2,np.diag([0.25,0.]),t)
th=0.5*np.angle(np.sum(phi**2)); phi=phi*np.exp(-1j*th); X=(np.exp(s*t)[:,None]*phi[None,:]).real; phi=phi*0.9*np.max(abs(X))/np.max(abs(phi))
T=2*np.pi/s.imag; m=t<=T
ax2.fill(np.r_[0,X[m,0],0],np.r_[0,X[m,1],0],color=c['orange'],alpha=0.25,lw=0)
ax2.plot(X[:,0],X[:,1],'-',color=c['orange'],lw=1.0)
for v,lab,col in [(phi.real,r'$\operatorname{Re}\bm{\phi}$','k'),(phi.imag,r'$\operatorname{Im}\bm{\phi}$',c['darkgreen'])]:
    ax2.annotate('',xy=v,xytext=(0,0),arrowprops=dict(arrowstyle='->',color=col,lw=1.2)); ax2.text(*(v*1.18+(np.array([-0.02,0.09]) if col=='k' else np.array([0.04,-0.04]))),lab,color=col,ha='center',fontsize=8)
ax2.set_title(r'non-classical: $S_{12}\neq 0$')
for A in (ax1,ax2):
    R=1.3*np.max(abs(X)); A.set_xlim(-R,R); A.set_ylim(-R,R); A.set_aspect('equal'); A.set_xlabel(r'$x_1$'); A.set_ylabel(r'$x_2$')
# 3-DOF chain, dashpot at DOF1
M3=np.eye(3); K3=np.array([[1,0.03,0.05],[0.03,1.06,0.05],[0.05,0.05,1.5]])
t3=np.linspace(0,13,4001); X,phi,s=orbit(M3,K3,np.diag([0.1,0,0]),t3)
th=0.5*np.angle(np.sum(phi**2)); phi=phi*np.exp(-1j*th); X=(np.exp(s*t3)[:,None]*phi[None,:]).real
sc=np.max(abs(X)); pr=phi.real/np.linalg.norm(phi.real); Q,_=np.linalg.qr(np.c_[phi.real,phi.imag])
u,v=np.meshgrid(np.linspace(-0.9,0.9,2),np.linspace(-0.9,0.9,2)); P=sc*(Q[:,0][:,None,None]*u+Q[:,1][:,None,None]*v)
ax3.plot_surface(P[0],P[1],P[2],color=c['orange'],alpha=0.15,lw=0)
ax3.plot(X[:,0],X[:,1],X[:,2],'-',color=c['orange'],lw=0.9)
T3=2*np.pi/s.imag; m3=t3<=T3; ax3.plot_trisurf(np.r_[0,X[m3,0]],np.r_[0,X[m3,1]],np.r_[0,X[m3,2]],triangles=[[0,j,j+1] for j in range(1,m3.sum())],color=c['orange'],alpha=0.2,lw=0)
Xc,_,_=orbit(M3,K3,0.05*K3,t3); Xc=Xc*0.8*sc/np.max(abs(Xc)); ax3.plot(Xc[:,0],Xc[:,1],Xc[:,2],'-',color=c['blue'],lw=1.2)
ax3.set_xlabel(r'$x_1$',labelpad=-8); ax3.set_ylabel(r'$x_2$',labelpad=-8); ax3.set_zlabel(r'$x_3$',labelpad=-8)
lim=0.9*sc; ax3.set_xlim(-lim,lim); ax3.set_ylim(-lim,lim); ax3.set_zlim(-lim,lim); ax3.set_xticklabels([]); ax3.set_yticklabels([]); ax3.set_zticklabels([]); ax3.set_title(r'3-DOF: $\bm{S}$ spans the modal plane',pad=0); nrm=np.cross(Q[:,0],Q[:,1]); cam=nrm+0.55*Q[:,0]; cam/=np.linalg.norm(cam)
if cam[2]<0: cam=-cam
ax3.view_init(np.degrees(np.arcsin(cam[2])),np.degrees(np.arctan2(cam[1],cam[0])))
Sxv=np.trapezoid(X[:,:,None]*np.gradient(X,t3,axis=0)[:,None,:],t3,axis=0); S=(Sxv-Sxv.T)/2
print("3-DOF complex mode: singular values of S:",np.linalg.svd(S)[1])
for A,l in zip((ax1,ax2),'ab'): A.text(0.03,0.92,f'({l})',transform=A.transAxes)
ax3.text2D(0.0,0.92,'(c)',transform=ax3.transAxes)
pp.latexify(fig); fig.tight_layout(); fig.savefig('../figures/fig_circulation.pdf')
