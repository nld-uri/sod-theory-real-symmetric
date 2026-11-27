import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'SOD-toolbox', 'python'))
import sodtoolbox as _st
import numpy as np
from scipy.linalg import eigh, eig, expm, solve_continuous_lyapunov as lyap
n=3
M=np.diag([1.0,2.0,1.5]); kk=[1.0,3.0,2.0,1.5]
K=np.array([[kk[0]+kk[1],-kk[1],0],[-kk[1],kk[1]+kk[2],-kk[2]],[0,-kk[2],kk[2]+kk[3]]])
w2,Phi=eigh(K,M); w=np.sqrt(w2); Mi=np.linalg.inv(M)
def ee_state(rng,P=None,om=None):
    """Project IC convention: equal-energy LNM sum with random phase. Mass-normalized LNMs P, frequencies om;
       q_k = cos(th_k)/om_k, qdot_k = -sin(th_k), th_k ~ U(0, 2 pi): every mode holds energy 1/2 at t = 0."""
    P=Phi if P is None else P; om=w if om is None else om
    th=rng.uniform(0,2*np.pi,len(om)); return np.r_[P@(np.cos(th)/om),P@(-np.sin(th))]
def rayleigh(z):
    b=2*z/(w[0]+w[2]); a=b*w[0]*w[2]; return a*M+b*K
def Astate(C):
    return np.block([[np.zeros((n,n)),np.eye(n)],[-Mi@K,-Mi@C]])
def trajectory(C,z0,t):
    """exact free response z(t)=expm(As t) z0 via modal decomposition; returns x,v,a (N x n)"""
    As=Astate(C); s,V=eig(As); c=np.linalg.solve(V,z0)
    Z=(np.exp(np.outer(t,s))*c)@V.T; Zd=(np.exp(np.outer(t,s))*(c*s))@V.T
    return Z[:,:n].real, Z[:,n:].real, Zd[:,n:].real
def trap(F,t):   # time-average of F(t) (N x ... ) by trapezoid
    return np.trapezoid(F,t,axis=0)/(t[-1]-t[0])
def covs(x,v,a,t):
    Sx=trap(x[:,:,None]*x[:,None,:],t); Sv=trap(v[:,:,None]*v[:,None,:],t)
    Sxv=trap(x[:,:,None]*v[:,None,:],t); Sva=trap(v[:,:,None]*a[:,None,:],t)
    T=t[-1]-t[0]; Bd=(np.outer(x[-1],v[-1])-np.outer(x[0],v[0]))/T
    return Sx,Sv,Sxv,Sva,Bd
def sod(Sx,Sv):              # standard SOD from covariances (SOD Toolbox pencil); omega ascending, unit-norm covectors
    mu,Psi=_st.sod_pencil(Sx,Sv); return np.sqrt(mu),Psi/np.linalg.norm(Psi,axis=0)
def csod(Sx,Sv,Bd):          # boundary-corrected SOD: A~^T = Sx^-1 (Sv - Bd)
    return _st.csod(Sx,Sv,Bd)
def modal_true(C):
    s,V=eig(Astate(C)); keep=s.imag>0; s=s[keep]; V=V[:n,keep]; i=np.argsort(abs(s)); return s[i],V[:,i]
def dcsod(x,v,t,Sx,Sv,Sxv,Bd,iters=400,tol=1e-13,relax=1.0):
    """damping-corrected SOD (acceleration-free, assumes Caughey/modal damping B = Phi Z Phi^-1).
       E1: Sv - Bd = Sx A^T + Sxv B^T ;  modal energy balance for decay rates."""
    T=t[-1]-t[0]; Bh=np.zeros((n,n)); wold=0
    for k in range(iters):
        mu,Psi=eig(np.linalg.solve(Sx,Sv-Bd-Sxv@Bh.T)); mu=mu.real; Psi=Psi.real
        i=np.argsort(mu); mu=mu[i]; Psi=Psi[:,i]; om=np.sqrt(mu)
        q=x@Psi; qd=v@Psi                              # smooth (modal) coordinates
        dE=((qd[-1]**2+mu*q[-1]**2)-(qd[0]**2+mu*q[0]**2))/2/T   # modal energy change rate
        c=-dE/trap(qd**2,t)                               # 2 zeta omega
        Ph=np.linalg.inv(Psi).T                           # smooth modes (right eigvecs of A)
        Bh=(1-relax)*Bh+relax*(Ph@np.diag(c)@np.linalg.inv(Ph))
        if np.max(abs(om-wold))<tol: break
        wold=om
    return om, c/(2*om), Ph, k
from scipy.optimize import least_squares
def dcsod_newton(x,v,t,Sx,Sv,Sxv,Bd):
    """per-mode nonlinear eigenproblem: (Sv-Bd-mu*Sx-c*Sxv) psi = 0, c = modal energy-decay rate(psi,mu)
       seeded from corrected SOD; solved by Gauss-Newton (least_squares)."""
    T=t[-1]-t[0]; G=Sv-Bd
    dX=(np.outer(x[-1],x[-1])-np.outer(x[0],x[0]))/T; dV=(np.outer(v[-1],v[-1])-np.outer(v[0],v[0]))/T
    def cfun(psi,mu): return -(psi@dV@psi+mu*psi@dX@psi)/(2*psi@Sv@psi)
    om0,Psi0=csod(Sx,Sv,Bd); out=[]
    for i in range(n):
        p0=Psi0[:,i]/np.linalg.norm(Psi0[:,i]); y0=np.r_[p0,om0[i]**2]
        def res(y):
            psi,mu=y[:n],y[n]; c=cfun(psi,mu)
            return np.r_[(G-mu*Sx-c*Sxv)@psi/np.linalg.norm(G), psi@psi-1]
        s=least_squares(res,y0,xtol=1e-15,ftol=1e-15,gtol=1e-15)
        psi,mu=s.x[:n],s.x[n]; out.append((np.sqrt(mu),cfun(psi,mu)/(2*np.sqrt(mu)),psi))
    om=np.array([o[0] for o in out]); zz=np.array([o[1] for o in out]); Psi=np.array([o[2] for o in out]).T
    return om,zz,Psi
def dcsod_homotopy(x,v,t,Sx,Sv,Sxv,Bd,steps=20):
    """continuation in s: (Sv-Bd-mu*Sx - s*c(psi,mu)*Sxv) psi = 0, s:0->1 ; s=0 is corrected SOD."""
    T=t[-1]-t[0]; G=Sv-Bd; g=np.linalg.norm(G)
    dX=(np.outer(x[-1],x[-1])-np.outer(x[0],x[0]))/T; dV=(np.outer(v[-1],v[-1])-np.outer(v[0],v[0]))/T
    cfun=lambda psi,mu: -(psi@dV@psi+mu*psi@dX@psi)/(2*psi@Sv@psi)
    om0,Psi0=csod(Sx,Sv,Bd); om=[];zz=[];PS=[]
    for i in range(n):
        y=np.r_[Psi0[:,i]/np.linalg.norm(Psi0[:,i]),om0[i]**2]
        for s_ in np.linspace(0,1,steps+1)[1:]:
            res=lambda y:np.r_[(G-y[n]*Sx-s_*cfun(y[:n],y[n])*Sxv)@y[:n]/g, y[:n]@y[:n]-1]
            y=least_squares(res,y,xtol=1e-15,ftol=1e-15,gtol=1e-15).x
        om.append(np.sqrt(y[n])); zz.append(cfun(y[:n],y[n])/(2*np.sqrt(y[n]))); PS.append(y[:n])
    return np.array(om),np.array(zz),np.array(PS).T
def dcsod_multi(x,v,t,Sx,Sv,Sxv,Bd,steps=20):
    """homotopy from several seeds; keep n distinct roots with smallest residual."""
    T=t[-1]-t[0]; G=Sv-Bd; g=np.linalg.norm(G)
    dX=(np.outer(x[-1],x[-1])-np.outer(x[0],x[0]))/T; dV=(np.outer(v[-1],v[-1])-np.outer(v[0],v[0]))/T
    cfun=lambda psi,mu: -(psi@dV@psi+mu*psi@dX@psi)/(2*psi@Sv@psi)
    seeds=[]
    for om0,P0 in [csod(Sx,Sv,Bd),sod(Sx,Sv)]:
        for i in range(n):
            for f in [1.0,0.7,1.4]: seeds.append(np.r_[P0[:,i]/np.linalg.norm(P0[:,i]),(f*om0[i])**2])
    roots=[]
    for y in seeds:
        for s_ in np.linspace(0,1,steps+1)[1:]:
            res=lambda y:np.r_[(G-y[n]*Sx-s_*cfun(y[:n],y[n])*Sxv)@y[:n]/g, y[:n]@y[:n]-1]
            sol=least_squares(res,y,xtol=1e-15,ftol=1e-15,gtol=1e-15); y=sol.x
        if y[n]>0: roots.append((np.linalg.norm(sol.fun),np.sqrt(y[n]),y[:n]))
    roots.sort(key=lambda r:r[0]); keep=[]
    for r in roots:
        if all(abs(r[1]/k[1]-1)>1e-5 for k in keep): keep.append(r)
        if len(keep)==n: break
    keep.sort(key=lambda r:r[1])
    om=np.array([k[1] for k in keep]); PS=np.array([k[2] for k in keep]).T
    zz=np.array([cfun(k[2],k[1]**2)/(2*k[1]) for k in keep]); return om,zz,PS
def sssod(x,v,a,t,reduced=True):
    """state-space SOD: A_s = <zdot z^T> <z z^T>^-1, z=[x;v].
       reduced=True: only skew(<a v^T>) uses acceleration; the rest from x, v and boundary terms."""
    T=t[-1]-t[0]; m=lambda p,q: trap(p[:,:,None]*q[:,None,:],t)
    Sx,Sv,Sxv=m(x,x),m(v,v),m(x,v); Svx=Sxv.T
    if reduced:
        Sax=(np.outer(v[-1],x[-1])-np.outer(v[0],x[0]))/T - Sv          # by parts: <a x^T> = [v x^T]/T - <v v^T>
        Fav=m(a,v); skew=(Fav-Fav.T)/2
        Sav=(np.outer(v[-1],v[-1])-np.outer(v[0],v[0]))/(2*T) + skew     # sym part = boundary
    else:
        Sax=m(a,x); Sav=m(a,v)
    Sz=np.block([[Sx,Sxv],[Svx,Sv]]); Szdz=np.block([[Svx,Sv],[Sax,Sav]])
    As=Szdz@np.linalg.inv(Sz); s,V=eig(As); keep=s.imag>0; s=s[keep]; V=V[:n,keep]; i=np.argsort(abs(s))
    return s[i],V[:,i]
def cmac(a,b): return abs(np.vdot(a,b))**2/(np.vdot(a,a).real*np.vdot(b,b).real)
