"""Phase 3: noise and sampling study for real SOD on finite windows of linear free decay.
   3-DOF chain (common.py), Rayleigh zeta=0.01, 30 random ICs. Displacements sampled at spp samples per
   shortest period, white measurement noise at a fraction of each channel's window RMS.
   Estimators (all real, symmetric):
     SOD-cd   : central-difference velocity
     SOD-sg   : Savitzky-Golay velocity (window 11, order 3) on noisy data
     sym-end  : symmetric boundary correction, end values from the raw end samples
     sym-fit  : symmetric boundary correction, end values from quadratic fits over m end samples
   Metric: median over ICs of the worst-mode relative frequency error."""
import numpy as np
from scipy.signal import savgol_filter
from scipy.linalg import eigh
from common import ee_state, w, n, rayleigh, trajectory
T1=2*np.pi/w[0]
C=rayleigh(0.01); rng=np.random.default_rng(11)
def endfit(y,t,m,side):
    idx=slice(0,m) if side==0 else slice(len(t)-m,len(t)); tt=t[idx]-t[idx][0 if side==0 else -1]
    p=np.polyfit(tt,y[idx],2); return p[2],p[1]           # value, derivative at the end point (tt=0)
def ests(x,t,dt,m=None):
    xc=x[1:-1]; vc=(x[2:]-x[:-2])/(2*dt); tc=t[1:-1]; N=len(tc); T=tc[-1]-tc[0]
    Sx=xc.T@xc/N; Sv=vc.T@vc/N; out={}
    out['SOD-cd']=np.sqrt(np.sort(eigh(Sv,Sx,eigvals_only=True)))
    vs=savgol_filter(x,11,3,deriv=1,delta=dt,axis=0)[1:-1]; out['SOD-sg']=np.sqrt(np.sort(eigh(vs.T@vs/N,Sx,eigvals_only=True)))
    Bd=(np.outer(xc[-1],vc[-1])-np.outer(xc[0],vc[0]))/T
    def symc(Bd):
        mu=np.linalg.eigvals(np.linalg.solve(Sx,Sv-(Bd+Bd.T)/2)).real
        return np.sqrt(np.sort(mu)) if np.all(mu>0) else np.full(n,np.nan)
    out['sym-end']=symc(Bd)
    m=m or max(5,int(0.1*N/ (T/T1)))                        # ~0.1 period per end
    x0=np.zeros(n);v0=np.zeros(n);x1=np.zeros(n);v1=np.zeros(n)
    for j in range(n):
        x0[j],v0[j]=endfit(xc[:,j],tc,m,0); x1[j],v1[j]=endfit(xc[:,j],tc,m,1)
    out['sym-fit']=symc((np.outer(x1,v1)-np.outer(x0,v0))/T)
    # lagged SOD: symmetric lag-L covariances; white noise drops out for L>=3 (central difference spans +-1)
    Lg=3; sy=lambda A: (A+A.T)/2
    SxL=sy(xc[:-Lg].T@xc[Lg:]/(N-Lg)); SvL=sy(vc[:-Lg].T@vc[Lg:]/(N-Lg))
    mu=eigh(SvL,SxL,eigvals_only=True) if np.all(np.linalg.eigvalsh(SxL)>0) else np.full(n,np.nan)
    out['SOD-lag']=np.sqrt(np.sort(mu)) if np.all(mu>0) else np.full(n,np.nan)
    # lagged symmetric boundary correction: int xdot(t) xdot(t+tau)^T = [x(t) xdot(t+tau)^T] - int x(t) xddot(t+tau)^T
    TL=(N-Lg-1)*dt; BL=(np.outer(xc[N-Lg-1],vc[N-1])-np.outer(xc[0],vc[Lg]))/TL
    out['sym-lag']=(lambda mu: np.sqrt(np.sort(mu)) if np.all(mu>0) else np.full(n,np.nan))(np.linalg.eigvals(np.linalg.solve(SxL,SvL-sy(BL))).real)
    return out
if __name__=="__main__":
    for L in [3.0]:
        for spp in [10,25,60,150]:
            dt=(2*np.pi/w[-1])/spp
            for nl in [0,1e-3,1e-2,5e-2]:
                R={}
                for r in range(30):
                    z0=ee_state(rng); t=np.arange(0,L*T1,dt); x,_,_=trajectory(C,z0,t)
                    xn=x+nl*x.std(0)*rng.standard_normal(x.shape)
                    for k,v in ests(xn,t,dt).items(): R.setdefault(k,[]).append(np.max(abs(v/w-1)))
                print(f"T={L}T1 spp={spp:3d} noise={nl:6.3f}: "+" | ".join(f"{k} {np.nanmedian(v):.1e}" + (f"({np.isnan(v).sum()} nonPD)" if np.isnan(v).any() else "") for k,v in R.items()),flush=True)
