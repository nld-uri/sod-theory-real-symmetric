"""Noise-sweep data for SOD-theory (linear, t9 estimators) and SOD-NNM (nulling, t10). Saves figdata_noise.npz."""
import numpy as np, warnings; warnings.filterwarnings("ignore")
import t9_noise_sampling as t9
from t9_noise_sampling import ests, trajectory, C, w, n, T1
from common import ee_state
rng=np.random.default_rng(11); keys=['SOD-cd','SOD-sg','sym-end','SOD-lag','sym-lag']
lev=np.r_[0,np.geomspace(1e-4,1e-1,10)]; outA=[]
for spp in [60,150]:
    dt=(2*np.pi/w[-1])/spp
    for nl in lev:
        R={k:[] for k in keys}
        for r in range(30):
            z0=ee_state(rng); t=np.arange(0,3*T1,dt); x,_,_=trajectory(C,z0,t)
            xn=x+nl*x.std(0)*rng.standard_normal(x.shape); e=ests(xn,t,dt)
            for k in keys: R[k].append(np.max(abs(e[k]/w-1)))
        outA.append([spp,nl]+[np.nanmedian(R[k]) for k in keys]+[np.mean(np.isnan(R[k])) for k in keys]); print(outA[-1][:4],flush=True)
# nulling under noise (2-DOF NNM1, H=71)
from scipy.integrate import solve_ivp
from scipy.linalg import eigh
from nl import nnm_backbone, f
b=nnm_backbone(1,amps=np.array([0.5,1.5,3.0]))[-1]; a=b['a']; wn=b['w']; Th=np.pi/wn
s=solve_ivp(f,[0,2*Th],[a,b['shape']*a,0,0],rtol=1e-12,atol=1e-13,dense_output=True)
tt=np.linspace(0,2*Th,4097)[:-1]; Xk=(np.fft.rfft(s.sol(tt)[:2].T,axis=0)*2/4096).real
outB=[]; rng=np.random.default_rng(5)
for spp in [60,120,240]:
    dt=2*Th/spp; t=np.arange(0,20*Th,dt); X=s.sol(np.mod(t,2*Th))[:2].T
    for nl in lev:
        E=[];Lk=[];El=[];Ll=[]
        for r in range(20):
            Xn=X+nl*X.std(0)*rng.standard_normal(X.shape); xc=Xn[1:-1]; v=(Xn[2:]-Xn[:-2])/(2*dt); N=len(xc)
            mu,P=eigh(v.T@v/N,xc.T@xc/N); p=P[:,0]; E.append(abs(np.sqrt(mu[0])/wn-1)); Lk.append(abs(p@Xk[3])/abs(p@Xk[1]))
            L=3; sy=lambda A:(A+A.T)/2; SxL=sy(xc[:-L].T@xc[L:]); SvL=sy(v[:-L].T@v[L:])
            try: mu,P=eigh(SvL,SxL); p=P[:,0]; El.append(abs(np.sqrt(mu[0])/wn-1)); Ll.append(abs(p@Xk[3])/abs(p@Xk[1]))
            except Exception: El.append(np.nan); Ll.append(np.nan)
        outB.append([spp,nl,np.median(E),np.median(Lk),np.nanmedian(El),np.nanmedian(Ll)])
np.savez('figdata_noise.npz',A=np.array(outA),B=np.array(outB),X3raw=np.linalg.norm(Xk[3])/np.linalg.norm(Xk[1]))
print("done")
