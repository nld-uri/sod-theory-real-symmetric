"""Reproduce Farooq & Feeny (JSV 316, 2008) Fig. 5 with exact Lyapunov covariances and explain it with the
   damped identity Sigma_v = Sigma_x A^T + S B^T. Their system: 8-DOF chain, M=diag(2,1,...,1), C=cM (B=cI),
   white noise at mass 1 only. With B=cI the bias term is exactly c*S."""
import numpy as np
from scipy.linalg import eigh, eig, solve_continuous_lyapunov as lyap
n=8; M=np.diag([2.]+[1.]*7)
K=2*np.eye(n)-np.eye(n,k=1)-np.eye(n,k=-1); K[-1,-1]=1.0
w2,Phi=eigh(K,M); w=np.sqrt(w2); Mi=np.linalg.inv(M)
print("omega_n (paper Table 1: 0.1838 0.5266 ...):",np.round(w,4))
G=np.vstack([np.zeros((n,n)),Mi]); W=np.zeros((n,n)); W[0,0]=1.0
print(" zeta1   w1_SOD   err%   | kappa   | err% with c*S removed | mode-1 rel err | worst-mode rel err")
for z1 in [0.027,0.1,0.2,0.4,0.6,0.8]:
    c=2*z1*w[0]; A=np.block([[np.zeros((n,n)),np.eye(n)],[-Mi@K,-c*np.eye(n)]])
    P=lyap(A,-G@W@G.T); Sx,Sv,S=P[:n,:n],P[n:,n:],P[:n,n:]
    lam=np.sort(eig(Sx,Sv)[0].real)[::-1]; wS=1/np.sqrt(lam)
    lam2=np.sort(eig(Sx,Sv-c*S)[0].real)[::-1]; wS2=1/np.sqrt(lam2)   # identity: Sv - S B^T = Sx A^T (B = cI)
    Sxh=np.linalg.inv(np.real(eigh(Sx)[1]@np.diag(np.sqrt(eigh(Sx)[0]))@eigh(Sx)[1].T))
    Svh=np.linalg.inv(np.real(eigh(Sv)[1]@np.diag(np.sqrt(eigh(Sv)[0]))@eigh(Sv)[1].T))
    kap=np.linalg.norm(Sxh@S@Svh,2)
    print(f" {z1:5.3f}  {wS[0]:.4f}  {100*(wS[0]/w[0]-1):6.2f}  | {kap:.3f}  | {100*np.max(abs(wS2/w-1)):.1e} | {wS[0]/w[0]-1:+.2e} | {np.max(abs(wS/w-1)):.2e}")
