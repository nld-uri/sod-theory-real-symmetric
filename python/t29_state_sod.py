"""Usage: python3 t29_state_sod.py [damping scale].
   State-space SOD: symmetric pencil <ydot ydot^T> psi = lambda <y y^T> psi, y = (x, xdot).
   Test on a 3-DOF chain with non-proportional damping, free decay from random initial states.
   Claim to test: if modal planes are uncorrelated and each modal plane is isotropic in real modal coordinates,
   the values come in pairs lambda = 1/|s_i|^2 (|s_i| = undamped-like natural frequency of the damped mode)
   and each pair of covectors spans the dual of the plane (Re v_i, Im v_i). Compare with configuration SOD."""
import numpy as np
from scipy.linalg import eigh, eig
from scipy.integrate import solve_ivp
rng=np.random.default_rng(3)
M=np.diag([1.0,1.3,0.8]); k=np.array([1.0,1.4,0.9,1.2]); K=np.diag(k[:-1]+k[1:])-np.diag(k[1:-1],1)-np.diag(k[1:-1],-1)
import sys
sc=float(sys.argv[1]) if len(sys.argv)>1 else 1.0
C=np.zeros((3,3)); C[0,0]=0.08; C[2,2]=0.01; C+=0.002*K; C*=sc              # non-proportional: discrete dashpots
n=3; wLm2,PLm=eigh(K,M); wLm=np.sqrt(wLm2)
A=np.block([[np.zeros((n,n)),np.eye(n)],[-np.linalg.solve(M,K),-np.linalg.solve(M,C)]])
s,V=eig(A); o=[i for i in np.argsort(abs(s)) if s[i].imag>0]; s=s[o]; V=V[:,o]
print("|s_i| =",np.round(abs(s),6),"  zeta_i =",np.round(-s.real/abs(s),4),"  undamped w =",np.round(np.sqrt(eigh(K,M,eigvals_only=True)),6))
def run(T,nrec=20,dt=0.01):
    Sy=0; Syd=0; Sx=0; Sv=0
    for r in range(nrec):
        th=rng.uniform(0,2*np.pi,n); y0=np.r_[PLm@(np.cos(th)/wLm),PLm@(-np.sin(th))]; t=np.arange(0,T,dt)   # equal-energy LNM sum, random phase
        Y=solve_ivp(lambda t,y:A@y,[0,T],y0,t_eval=t,rtol=1e-11,atol=1e-13).y.T; Yd=Y@A.T   # exact derivative of the state
        Sy+=Y.T@Y; Syd+=Yd.T@Yd; Sx+=Y[:,:n].T@Y[:,:n]; Sv+=Y[:,n:].T@Y[:,n:]
    lam,Psi=eigh(Syd,Sy); lc=eigh(Sv,Sx,eigvals_only=True)
    return np.sqrt(lam),Psi,np.sqrt(lc)
for T in [50,200,1000]:
    w,Psi,wc=run(T)
    # plane recovery: angle between span of covector pair (dual) and dual of modal plane: compare Psi pair span with span{u_i} left eigvecs
    VL=np.linalg.inv(np.c_[V,V.conj()]).conj().T[:, :n]           # left eigenvectors (columns), u_i^H y = q_i
    ang=[]
    for i in range(n):
        Q1=np.linalg.qr(Psi[:,2*i:2*i+2])[0]; Q2=np.linalg.qr(np.c_[VL[:,i].real,VL[:,i].imag])[0]
        ang.append(np.degrees(np.arccos(min(1,np.linalg.svd(Q1.T@Q2,compute_uv=False).min()))))
    print(f"T={T:5d}: state SOD sqrt(1/lambda) = {np.round(w,5)} | rel err vs |s|: {np.round(np.abs(w.reshape(-1,2)/abs(s)[:,None]-1).max(1),6)} "
          f"| pair geometric mean err {np.round(np.sqrt(w[0::2]*w[1::2])/abs(s)-1,6)} | plane angle (deg) {np.round(ang,2)} | config SOD err {np.round(wc/abs(s)-1,5)}")
