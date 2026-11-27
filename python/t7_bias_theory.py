"""Analytical SOD bias under stationary white-noise excitation (modal coordinates, mass-normalized Phi).
   Modal identity: G_v = G_x Omega^2 + G_s Bt^T,  Bt = Phi^T C Phi,  G_s = skew<eta eta_dot^T>.
   Classical damping (Bt diagonal): virial defect is zero; bias is second order:
       dw_i/w_i ~ 2 zeta_i^2 sum_j s_ij^2/(w_i^2 - w_j^2),   s_ij = Gs_ij/sqrt(Gx_ii Gx_jj).
   Non-classical: first-order virial defect delta_i = sum_j Gs_ij Bt_ji /(w_i^2 Gx_ii); dw_i/w_i ~ delta_i/2."""
import numpy as np
from scipy.linalg import eigh, eig, solve_continuous_lyapunov as lyap
rng=np.random.default_rng(7); n=3
M=np.diag([1.0,2.0,1.5]); k=[1.0,3.0,2.0,1.5]
K=np.array([[k[0]+k[1],-k[1],0],[-k[1],k[1]+k[2],-k[2]],[0,-k[2],k[2]+k[3]]])
w2,Phi=eigh(K,M); w=np.sqrt(w2); Mi=np.linalg.inv(M)
def covs(C,W):
    A=np.block([[np.zeros((n,n)),np.eye(n)],[-Mi@K,-Mi@C]]); G=np.vstack([np.zeros((n,n)),Mi])
    P=lyap(A,-G@W@G.T); return P[:n,:n],P[n:,n:],P[:n,n:]
def sodw(Sx,Sv): lam=eig(Sx,Sv)[0].real; return np.sort(1/np.sqrt(lam))
Pinv=np.linalg.inv(Phi); out={'classical':[],'nonclassical':[]}
for r in range(300):
    Wr=rng.standard_normal((n,n)); W=Wr@Wr.T+0.1*np.eye(n)
    if r%2==0:
        z=10**rng.uniform(-2.5,-0.7); b=2*z/(w[0]+w[2]); a=b*w[0]*w[2]; C=a*M+b*K; kind='classical'
    else:
        C=np.diag([10**rng.uniform(-2.5,-0.5),0,0]); kind='nonclassical'
    Sx,Sv,S=covs(C,W); err=sodw(Sx,Sv)/w-1
    Gx=Pinv@Sx@Pinv.T; Gs=Pinv@((S-S.T)/2)@Pinv.T; Bt=Phi.T@C@Phi
    if kind=='classical':
        zeta=np.diag(Bt)/(2*w); s=Gs/np.sqrt(np.outer(np.diag(Gx),np.diag(Gx)))
        pred=np.array([2*zeta[i]**2*sum(s[i,j]**2/(w2[i]-w2[j]) for j in range(n) if j!=i) for i in range(n)])
    else:
        delta=np.array([sum(Gs[i,j]*Bt[j,i] for j in range(n) if j!=i)/(w2[i]*Gx[i,i]) for i in range(n)])
        pred=delta/2
    out[kind].append((err,pred))
for kind,L in out.items():
    E=np.array([e for e,p in L]).ravel(); Pp=np.array([p for e,p in L]).ravel()
    rel=np.abs(E-Pp)/np.maximum(np.abs(E),1e-300)
    small=np.abs(E)<1e-3
    print(f"{kind:12s}: |err| range {np.abs(E).min():.1e}-{np.abs(E).max():.1e}; relative mismatch of prediction: "
          f"median {np.median(rel):.1e}, 90% {np.quantile(rel,0.9):.1e}; for |err|<1e-3: median {np.median(rel[small]):.1e}, max {rel[small].max():.1e}")
