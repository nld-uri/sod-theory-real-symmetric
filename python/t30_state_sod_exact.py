"""State-space SOD exactness. y = P eta, eta = real modal coordinates (one 2D plane per complex pair),
   eta_dot = Lam eta, Lam = blockdiag(L_i), L_i = [[sigma_i, omega_i], [-omega_i, sigma_i]].
   Sigma_y = P G P^T, Sigma_ydot = P Lam G Lam^T P^T. Claims:
   (a) if G is block diagonal (planes uncorrelated), the pencil (Sigma_ydot, Sigma_y) splits by plane; the two values
       of plane i satisfy mu_a mu_b = det(L_i)^2 = |s_i|^4, and the covector pair spans the dual of plane i;
   (b) mu_a = mu_b = |s_i|^2 iff G_i is proportional to I (isotropic plane);
   (c) with inter-plane correlation eps, the product error is O(eps^2) (second order), the plane angle O(eps).
   Check with random P, sigma, omega, G (no simulation needed: exact covariances)."""
import numpy as np
from scipy.linalg import eigh, block_diag, subspace_angles
rng=np.random.default_rng(0)
def blocks(sig,om): return [np.array([[s,o],[-o,s]]) for s,o in zip(sig,om)]
m=3; sig=-rng.uniform(0.01,0.3,m); om=np.sort(rng.uniform(0.5,3,m)); L=block_diag(*blocks(sig,om)); P=rng.standard_normal((2*m,2*m))
absS=np.hypot(sig,om)
def run(G,label):
    Sy=P@G@P.T; Syd=P@L@G@L.T@P.T; mu,Psi=eigh(Syd,Sy)
    # assign value pairs to planes by the dual-plane test: psi^T P e_j
    W=Psi.T@P; plane=np.argmax(np.add.reduceat(W**2,np.arange(0,2*m,2),axis=1),axis=1)
    out=[]
    for i in range(m):
        k=np.where(plane==i)[0]
        if len(k)!=2: out.append((np.nan,np.nan,np.nan)); continue
        prod=np.sqrt(np.sqrt(np.prod(mu[k])))/absS[i]-1
        ang=np.degrees(subspace_angles(Psi[:,k],np.linalg.inv(P).T[:,2*i:2*i+2]).max())
        out.append((prod,np.ptp(np.sqrt(mu[k]))/absS[i],ang))
    print(label+": "+" | ".join(f"plane {i+1}: (mu_a mu_b)^(1/4)/|s|-1={a:.1e}, split={b:.1e}, angle={c:.1e} deg" for i,(a,b,c) in enumerate(out)))
iso=block_diag(*[np.eye(2)*rng.uniform(0.5,2) for _ in range(m)])
aniso=block_diag(*[(lambda A:A@A.T)(rng.standard_normal((2,2))) for _ in range(m)])
run(iso,"(b) isotropic, uncorrelated   ")
run(aniso,"(a) anisotropic, uncorrelated ")
Ec=rng.standard_normal((2*m,2*m)); Ec=(Ec+Ec.T)/2
for i in range(m): Ec[2*i:2*i+2,2*i:2*i+2]=0
for eps in [1e-2,1e-3,1e-4]:
    run(aniso+eps*Ec,f"(c) anisotropic, eps={eps:.0e}  ")
# undamped real mode: plane coordinates (eta, eta_dot/omega); isotropy <=> <eta^2> = <eta_dot^2>/omega^2 (virial balance)
print("undamped: L_i = omega*[[0,1],[-1,0]], so state SOD returns omega^2 pairs; isotropy in (eta, eta_dot/omega) is the modal virial balance.")
