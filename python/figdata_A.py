"""Data for SOD-theory figures (saved to figdata_A.npz). Recomputes t4, t7, t1j, t6, t3, t9 results in array form."""
import numpy as np, warnings; warnings.filterwarnings("ignore")
from scipy.linalg import eigh, eig, sqrtm, solve_continuous_lyapunov as lyap
import common as cm
from common import ee_state, w, w2, Phi, n, M, K, Mi, rayleigh, trajectory, covs, sod, csod, modal_true
D={}
# ---- t4: SOD error vs delta/2 (per mode), windows ----
rng=np.random.default_rng(4); T1=2*np.pi/w[0]; Pinv=np.linalg.inv(Phi); rows=[]
for ci,C in enumerate([np.zeros((n,n)),rayleigh(0.05)]):
    for L in [1,3,10]:
        for r in range(30):
            z0=ee_state(rng); t=np.linspace(0,L*T1,int(3000*L)+1)
            x,v,a=trajectory(C,z0,t); Sx,Sv,Sxv,Sva,Bd=covs(x,v,a,t)
            Gx=Pinv@Sx@Pinv.T; Gv=Pinv@Sv@Pinv.T; d=np.diag(Gv)/(w2*np.diag(Gx))-1
            e=sod(Sx,Sv)[0]/w-1
            for i in range(n): rows.append([ci,L,e[i],d[i]/2])
D['t4']=np.array(rows)
# ---- t7: predicted vs actual under white noise ----
rng=np.random.default_rng(7); rows=[]
for r in range(300):
    Wr=rng.standard_normal((n,n)); W=Wr@Wr.T+0.1*np.eye(n)
    if r%2==0:
        z=10**rng.uniform(-2.5,-0.7); b=2*z/(w[0]+w[2]); a=b*w[0]*w[2]; C=a*M+b*K; kind=0
    else: C=np.diag([10**rng.uniform(-2.5,-0.5),0,0]); kind=1
    A=cm.Astate(C); G=np.vstack([np.zeros((n,n)),Mi]); P=lyap(A,-G@W@G.T); Sx,Sv,S=P[:n,:n],P[n:,n:],P[:n,n:]
    err=np.sort(1/np.sqrt(eig(Sx,Sv)[0].real))/w-1
    Gx=Pinv@Sx@Pinv.T; Gs=Pinv@((S-S.T)/2)@Pinv.T; Bt=Phi.T@C@Phi
    if kind==0:
        zeta=np.diag(Bt)/(2*w); s_=Gs/np.sqrt(np.outer(np.diag(Gx),np.diag(Gx)))
        pred=[2*zeta[i]**2*sum(s_[i,j]**2/(w2[i]-w2[j]) for j in range(n) if j!=i) for i in range(n)]
    else:
        pred=[sum(Gs[i,j]*Bt[j,i] for j in range(n) if j!=i)/(w2[i]*Gx[i,i])/2 for i in range(n)]
    Sxh=np.linalg.inv(np.real(sqrtm(Sx))); Svh=np.linalg.inv(np.real(sqrtm(Sv))); kap=np.linalg.norm(Sxh@S@Svh,2)
    s,_=modal_true(C); zmax=np.max(-s.real/abs(s))
    for i in range(n): rows.append([kind,err[i],pred[i],kap,zmax])
D['t7']=np.array(rows)
# ---- t6: Farooq-Feeny ----
n8=8; M8=np.diag([2.]+[1.]*7); K8=2*np.eye(n8)-np.eye(n8,k=1)-np.eye(n8,k=-1); K8[-1,-1]=1.0
w8=np.sqrt(eigh(K8,M8)[0]); M8i=np.linalg.inv(M8); G8=np.vstack([np.zeros((n8,n8)),M8i]); W8=np.zeros((n8,n8)); W8[0,0]=1
rows=[]
for z1 in np.linspace(0.005,0.85,40):
    c=2*z1*w8[0]; A=np.block([[np.zeros((n8,n8)),np.eye(n8)],[-M8i@K8,-c*np.eye(n8)]]); P=lyap(A,-G8@W8@G8.T)
    Sx,Sv,S=P[:n8,:n8],P[n8:,n8:],P[:n8,n8:]
    wS=np.sort(1/np.sqrt(eig(Sx,Sv)[0].real)); wC=np.sort(1/np.sqrt(eig(Sx,Sv-c*S)[0].real))
    Sxh=np.linalg.inv(np.real(sqrtm(Sx))); Svh=np.linalg.inv(np.real(sqrtm(Sv)))
    rows.append([z1,wS[0]/w8[0],np.max(abs(wC/w8-1)),np.linalg.norm(Sxh@S@Svh,2)])
D['t6']=np.array(rows)
# ---- t3: window length sweep ----
rng=np.random.default_rng(1); C0=np.zeros((n,n)); rows=[]
for L in np.geomspace(0.25,8,14):
    E=[]; bad=0
    for r in range(20):
        z0=ee_state(rng); t=np.linspace(0,L*T1,int(4000*max(L,1))+1)
        x,v,a=trajectory(C0,z0,t); Sx,Sv,Sxv,Sva,Bd=covs(x,v,a,t)
        mu=np.linalg.eigvals(np.linalg.solve(Sx,Sv-(Bd+Bd.T)/2)).real
        es=np.max(abs(np.sqrt(np.sort(mu))/w-1)) if np.all(mu>0) else np.nan; bad+=np.isnan(es)
        E.append([np.max(abs(sod(Sx,Sv)[0]/w-1)),es,np.max(abs(csod(Sx,Sv,Bd)[0]/w-1))])
    E=np.array(E); rows.append([L,np.median(E[:,0]),np.nanmedian(E[:,1]) if bad<20 else np.nan,np.median(E[:,2]),bad/20])
D['t3']=np.array(rows)
np.savez('figdata_A.npz',**D); print({k:v.shape for k,v in D.items()})
