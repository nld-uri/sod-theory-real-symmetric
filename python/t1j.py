from common import *
from scipy.linalg import sqrtm
rng=np.random.default_rng(5); out=[]
for r in range(400):
    zt=10**rng.uniform(-2.5,-0.5); nonprop=r%2
    C=rayleigh(zt) if not nonprop else (lambda c: np.diag([c,0,0]))(10**rng.uniform(-2,0))
    Wr=rng.standard_normal((n,n)); W=Wr@Wr.T*rng.uniform(0,1)+np.diag(rng.uniform(0,1,n))
    As=Astate(C); G=np.vstack([np.zeros((n,n)),Mi]); P=lyap(As,-G@W@G.T)
    Sx,Sv,S=P[:n,:n],P[n:,n:],P[:n,n:]
    kap=np.linalg.norm(np.real(np.linalg.inv(sqrtm(Sx))@S@np.linalg.inv(sqrtm(Sv))),2)
    s,_=modal_true(C); zet=-s.real/abs(s)
    err=np.max(abs(sod(Sx,Sv)[0]/w-1)); out.append([kap,np.max(zet),err,nonprop])
o=np.array(out)
for lab,m in [("classical",o[:,3]==0),("non-classical",o[:,3]==1)]:
    q=o[m]; ratio=q[:,2]/(q[:,0]*q[:,1])
    print(f"{lab:13s}: max err/(kappa*zeta_max) = {ratio.max():.2f}, median {np.median(ratio):.2f}; corr(log err, log kappa*zeta) = {np.corrcoef(np.log(q[:,2]+1e-16),np.log(q[:,0]*q[:,1]))[0,1]:.2f}; kappa range {q[:,0].min():.2e}-{q[:,0].max():.2f}")
