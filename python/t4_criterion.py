"""SOD exactness criterion: modal decorrelation (G_x, G_v diagonal) + per-mode virial balance.
   First-order: omega_hat_i/omega_i - 1 ~ delta_i/2,  delta_i = G_v,ii/(w_i^2 G_x,ii) - 1 ; off-diagonal effects O(eps^2)."""
from common import *
rng=np.random.default_rng(4); T1=2*np.pi/w[0]; Pinv=np.linalg.inv(Phi)
for C,lab in [(np.zeros((n,n)),"undamped windows"),(rayleigh(0.05),"Rayleigh 0.05 windows")]:
  for L in [1,3,10]:
    R=[]
    for r in range(30):
        z0=ee_state(rng); t=np.linspace(0,L*T1,int(3000*L)+1)
        x,v,a=trajectory(C,z0,t); Sx,Sv,Sxv,Sva,Bd=covs(x,v,a,t)
        Gx=Pinv@Sx@Pinv.T; Gv=Pinv@Sv@Pinv.T
        d=np.diag(Gv)/(w2*np.diag(Gx))-1
        ex=np.abs(Gx-np.diag(np.diag(Gx)))/np.sqrt(np.outer(np.diag(Gx),np.diag(Gx)))
        ev=np.abs(Gv-np.diag(np.diag(Gv)))/np.sqrt(np.outer(np.diag(Gv),np.diag(Gv)))
        eps=max(ex.max(),ev.max()); err=sod(Sx,Sv)[0]/w-1
        R.append([np.max(abs(err)),np.max(abs(err-d/2)),eps])
    R=np.array(R); print(f"{lab:22s} L={L:2}: median |SOD err| {np.median(R[:,0]):.1e} | |err - delta/2| {np.median(R[:,1]):.1e} | eps {np.median(R[:,2]):.1e} (eps^2 {np.median(R[:,2])**2:.1e})")
