"""SOD-theory (revision): explicit light-damping bias under stationary white forcing, at FIXED forcing covariance W.
   Modal form eta'' + B eta' + Om^2 eta = g, <g g^T> = F delta, F = Phi^T W Phi, B = Phi^T C Phi (mass-normalized Phi).
   Leading order in damping (B = O(eps), F = O(1)), from the stationary moment equations:
     X_ii = F_ii/(2 B_ii w_i^2),  Y_ij = [B_ij (F_ii/(2B_ii) + F_jj/(2B_jj)) - F_ij]/(w_j^2 - w_i^2)   (Y = skew <eta eta'^T>)
   Classical (B diagonal, B_ii = 2 z_i w_i):  w^/w - 1 = 32 z_i^3 sum_j z_j rho_ij^2 w_i^3 w_j^3/(w_i^2-w_j^2)^3   [O(z^4)]
   Non-classical:  w^/w - 1 = delta_i/2,  delta_i = (2B_ii/F_ii) sum_j B_ij [B_ij (F_ii/(2B_ii)+F_jj/(2B_jj)) - F_ij]/(w_j^2-w_i^2)   [O(eps^2)]
   Both vanish when F is proportional to B (forcing proportional to damping, W = a C)."""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov as lyap, eigh
rng=np.random.default_rng(4)
n=3; M=np.diag([1.,1.3,0.8]); k=np.array([1,1.4,0.9]); K=np.diag(k+np.r_[k[1:],0])-np.diag(k[1:],1)-np.diag(k[1:],-1)
w2,P=eigh(K,M); w=np.sqrt(w2)
def exact(C,W):
    A=np.block([[np.zeros((n,n)),np.eye(n)],[-np.linalg.solve(M,K),-np.linalg.solve(M,C)]]); Bm=np.vstack([np.zeros((n,n)),np.linalg.inv(M)])
    Sg=lyap(A,-Bm@W@Bm.T); mu,Ps=eigh(Sg[n:,n:],Sg[:n,:n])
    # match SOD frequencies to modes by MAC with Phi^{-T}
    Q=np.linalg.inv(P).T; order=[np.argmax([abs(Ps[:,j]@Q[:,i])/np.linalg.norm(Ps[:,j])/np.linalg.norm(Q[:,i]) for j in range(n)]) for i in range(n)]
    return np.sqrt(mu[order])/w-1
def predicted(C,W):
    B=P.T@C@P; F=P.T@W@P; out=np.zeros(n)
    for i in range(n):
        s=0
        for j in range(n):
            if j==i: continue
            s+=B[i,j]*(B[i,j]*(F[i,i]/(2*B[i,i])+F[j,j]/(2*B[j,j]))-F[i,j])/(w2[j]-w2[i])
        out[i]=0.5*(2*B[i,i]/F[i,i])*s
    return out
def predicted_classical(z,W):
    F=P.T@W@P; rho=F/np.sqrt(np.outer(np.diag(F),np.diag(F))); out=np.zeros(n)
    for i in range(n):
        out[i]=32*z[i]**3*sum(z[j]*rho[i,j]**2*w[i]**3*w[j]**3/(w2[i]-w2[j])**3 for j in range(n) if j!=i)
    return out
L=rng.normal(size=(n,n)); W=L@L.T
D=np.zeros((n,n)); D[0,0]=1
print("classical (modal damping z_i = s*(1,1.5,0.7)), fixed random W")
for s in [1e-3,3e-3,1e-2,3e-2]:
    z=s*np.array([1,1.5,0.7]); C=M@P@np.diag(2*z*w)@P.T@M
    e=exact(C,W); p=predicted_classical(z,W)
    print(f"  s={s:.0e}: exact {np.array2string(e,precision=3)}  formula {np.array2string(p,precision=3)}  max rel diff {np.max(abs(p/e-1)):.1e}")
print("non-classical (dashpot at DOF 1, coefficient s), fixed random W")
for s in [1e-3,3e-3,1e-2,3e-2]:
    C=s*D; e=exact(C,W); p=predicted(C,W)
    print(f"  s={s:.0e}: exact {np.array2string(e,precision=3)}  formula {np.array2string(p,precision=3)}  max rel diff {np.max(abs(p/e-1)):.1e}")
print("forcing proportional to damping, W = C (non-classical, s=0.05):",exact(0.05*D+0.01*K,0.05*D+0.01*K))
print("forcing proportional to damping, W = C, five random non-classical C:")
for t in range(5):
    Lc=rng.normal(size=(n,n)); Cr=0.3*(Lc@Lc.T); print("   max |w^/w-1| =",np.max(abs(exact(Cr,Cr))))
