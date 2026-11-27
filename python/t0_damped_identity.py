"""Note-1 checks: exact damped covariance identity, white-noise exactness (classical damping, W=M),
   free-decay SOD bias, non-proportional damping, SDOF free-decay phase formula. Exact Lyapunov covariances."""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov as lyap, eig, eigh
np.set_printoptions(precision=5, suppress=True)
# 3-DOF chain, unequal masses
M=np.diag([1.0,2.0,1.5]); k=[1.0,3.0,2.0,1.5]
K=np.array([[k[0]+k[1],-k[1],0],[-k[1],k[1]+k[2],-k[2]],[0,-k[2],k[2]+k[3]]])
w2,Phi=eigh(K,M); w=np.sqrt(w2); n=3
def statecov(C,W=None,z0=None):
    Mi=np.linalg.inv(M)
    A=np.block([[np.zeros((n,n)),np.eye(n)],[-Mi@K,-Mi@C]])
    if z0 is None:   # stationary white noise: A P + P A^T + G W G^T = 0
        G=np.vstack([np.zeros((n,n)),Mi]); Q=G@W@G.T
    else:            # free decay: integral of z z^T dt
        Q=np.outer(z0,z0)
    P=lyap(A,-Q); return P[:n,:n],P[n:,n:],P[:n,n:]
def sod(Sx,Sv):
    lam,Psi=eig(Sx,Sv); lam=lam.real; i=np.argsort(lam)[::-1]
    return lam[i],Psi[:,i].real
def report(tag,Sx,Sv,S=None):
    lam,Psi=sod(Sx,Sv)
    # MAC of smooth modes (inv(Psi)^T columns) vs Phi
    Phim=np.linalg.inv(Psi).T
    mac=np.abs(Phim.T@Phi)**2/np.outer((Phim**2).sum(0),(Phi**2).sum(0))
    print(f"{tag:42s} lam*w^2 =",lam*w2, " MACdiag=",np.diag(mac),
          "" if S is None else f" |S|/|Sx|={np.linalg.norm(S-S.T)/2/np.linalg.norm(Sx):.2e}")
print("omega_n =",w)
Cp=lambda a,b: a*M+b*K
for z in [0.01,0.1,0.3]:
    # Rayleigh damping giving ~zeta on modes 1 and 3
    b=2*z/(w[0]+w[2]); a=b*w[0]*w[2]; C=Cp(a,b)
    zeta=(a/w+b*w)/2
    print(f"\n--- Rayleigh damping, zeta_i = {zeta}")
    Sx,Sv,S=statecov(C,W=M); report("white noise, W=M (indep. modal forcing)",Sx,Sv,S)
    Wi=np.zeros((n,n)); Wi[0,0]=1
    Sx,Sv,S=statecov(C,W=Wi); report("white noise, force at DOF1 only",Sx,Sv,S)
    x0=Phi@np.array([1,1,1.0])
    Sx,Sv,_=statecov(C,z0=np.r_[x0,0*x0]); report("free decay, initial displacement",Sx,Sv)
    Sx,Sv,_=statecov(C,z0=np.r_[0*x0,M@x0*0+x0]); report("free decay, initial velocity",Sx,Sv)
print("\n--- non-proportional damping (dashpot on DOF1 only)")
for c in [0.02,0.2,0.6]:
    C=np.zeros((n,n)); C[0,0]=c
    Sx,Sv,S=statecov(C,W=M); report(f"white noise W=M, c1={c}",Sx,Sv,S)
print("\n--- checks")
x0=Phi@np.array([1,1,1.0]); print("x0 =",x0," M^-1 e1 =",np.linalg.inv(M)[:,0])
z=0.1; b=2*z/(w[0]+w[2]); a=b*w[0]*w[2]; C=Cp(a,b); Mi=np.linalg.inv(M)
Wi=np.zeros((n,n)); Wi[0,0]=1
Sx,Sv,S=statecov(C,W=Wi)
print("identity residual |Sv - Sx A^T - S B^T| =",np.linalg.norm(Sv-Sx@(Mi@K).T-S@(Mi@C).T))
# SDOF free decay, IC phase sweep: lam*w^2 vs phase of IC
for zz in [0.05,0.2]:
    ph=np.linspace(0,np.pi,7)
    out=[]
    for p in ph:
        A=np.array([[0,1],[-1,-2*zz]]); z0=np.array([np.cos(p),np.sin(p)])
        P=lyap(A,-np.outer(z0,z0)); out.append(P[0,0]/P[1,1])
    print(f"SDOF zeta={zz}: lam*w^2 over IC phase 0..pi:",np.array(out))
