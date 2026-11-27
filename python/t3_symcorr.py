"""Is there a symmetric (real, GSVD-compatible) finite-window correction? Compare SOD, sym-corrected SOD, and the
   exact non-symmetric LS pencil on short undamped windows."""
from common import *
rng=np.random.default_rng(1); T1=2*np.pi/w[0]; C0=np.zeros((n,n))
def symsod(Sx,Sv,Bd):
    lam,P=eigh(Sv-(Bd+Bd.T)/2,Sx); return np.sqrt(np.sort(lam))   # symmetric-definite pencil if Sv-symBd>0
for L in [0.25,0.5,1,2,5]:
    E=[]
    for r in range(20):
        z0=ee_state(rng); t=np.linspace(0,L*T1,int(4000*max(L,1))+1)
        x,v,a=trajectory(C0,z0,t); Sx,Sv,Sxv,Sva,Bd=covs(x,v,a,t)
        try: e1=np.max(abs(symsod(Sx,Sv,Bd)/w-1))
        except Exception: e1=np.nan
        E.append([np.max(abs(sod(Sx,Sv)[0]/w-1)),e1,np.max(abs(csod(Sx,Sv,Bd)[0]/w-1)),np.linalg.norm(Bd-Bd.T)/np.linalg.norm(Bd+Bd.T)])
    E=np.array(E); print(f"L={L}: median worst err  SOD {np.nanmedian(E[:,0]):.1e} | sym-corrected SOD {np.nanmedian(E[:,1]):.1e} | exact LS (nonsym) {np.nanmedian(E[:,2]):.1e} | skew/sym of Bd {np.median(E[:,3]):.2f} | not PD {int(np.isnan(E[:,1]).sum())}/20")
    ok=~np.isnan(E[:,1])
    print(f"      gain (all-case SOD median / PD-case corrected median) {np.nanmedian(E[:,0])/np.nanmedian(E[:,1]):.2f};"
          f"  gain on the same PD subset {np.median(E[ok,0])/np.median(E[ok,1]):.2f};  PD cases {ok.sum()}/20")
