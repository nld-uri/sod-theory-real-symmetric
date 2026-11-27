import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
from scipy.linalg import eig
K=np.array([[2.,-1.],[-1.,2.]]); knl=0.5; n=2
def f(t,y,beta=0.0):
    x,v=y[:2],y[2:]; a=-K@x-beta*K@v-np.array([knl*x[0]**3,0.]); return np.r_[v,a]
def H(x,v): return 0.5*np.sum(v*v,-1)+0.5*np.einsum('...i,ij,...j',x,K,x)+knl/4*x[...,0]**4
def nnm_backbone(sign=+1,amps=np.geomspace(0.05,3,40)):
    """shooting for synchronous NNMs of the conservative system.
       unknowns (x2_0, T/2); residual v(T/2)=0 with x(0)=(a,x2_0), v(0)=0 (time-reversal symmetry)."""
    out=[]; x20=sign*1.0; Th=np.pi/(1.0 if sign>0 else np.sqrt(3))
    for a in amps:
        def R(u):
            s=solve_ivp(f,[0,u[1]],[a,u[0]*a,0,0],rtol=1e-12,atol=1e-13); return s.y[2:,-1]
        u=fsolve(R,[x20,Th],xtol=1e-13); x20,Th=u
        s=solve_ivp(f,[0,2*Th],[a,x20*a,0,0],rtol=1e-12,atol=1e-13,dense_output=True)
        tt=np.linspace(0,2*Th,4001)[:-1]; Y=s.sol(tt)
        # SOD on one period of the NNM orbit (exact derivatives): Rice frequencies
        X=Y[:2].T; V=Y[2:].T; Sx=X.T@X; Sv=V.T@V; lam=np.sort(eig(Sx,Sv)[0].real)[::-1]
        # first-harmonic (fundamental) content of x1 -> Rice bias
        c=np.fft.rfft(X[:,0]); ratio3=abs(c[3])/abs(c[1])
        out.append(dict(a=a,shape=x20,w=np.pi/Th,E=H(np.array([a,x20*a]),np.zeros(2)),rice=1/np.sqrt(lam[0]),r3=ratio3))
    return out
if __name__=="__main__":
    for sg in [1,-1]:
        bb=nnm_backbone(sg)
        print("NNM",1 if sg>0 else 2)
        for b in bb[::6]+[bb[-1]]:
            print(f"  E={b['E']:.3e} w={b['w']:.5f} shape x2/x1={b['shape']:.4f} Rice(SOD)={b['rice']:.5f}  Rice/w-1={b['rice']/b['w']-1:.2e}  |X3/X1|={b['r3']:.3e}  4|X3/X1|^2={4*b['r3']**2:.2e}")
