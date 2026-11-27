from common import *
rng=np.random.default_rng(7); T1=2*np.pi/w[0]
cases=[("Rayleigh zeta=0.3",rayleigh(0.3)),("dashpot c1=0.6",np.diag([0.6,0,0])),("dashpot c1=3.0",np.diag([3.0,0,0])),("dashpot c13 skew-ish",np.array([[1.5,0,-1.2],[0,0.1,0],[-1.2,0,1.5]]))]
print("[2a] state-space SOD, windows of T1/2, 20 random ICs: worst rel. error in s_k, worst (1-MAC) of complex modes")
for lab,C in cases:
    st,Vt=modal_true(C); Er=[];Em=[];Ed=[]
    for r in range(20):
        z0=ee_state(rng); t=np.linspace(0,0.5*T1,20001); x,v,a=trajectory(C,z0,t)
        s1,V1=sssod(x,v,a,t,True); s2,V2=sssod(x,v,a,t,False)
        Er.append(np.max(abs(s1/st-1))); Ed.append(np.max(abs(s1-s2)/abs(st)))
        Em.append(max(1-cmac(V1[:,k],Vt[:,k]) for k in range(n)))
    zt=-st.real/abs(st)
    print(f"  {lab:22s} zeta={np.round(zt,3)}: |ds/s| {max(Er):.1e}, 1-MAC {max(Em):.1e}, reduced-vs-full {max(Ed):.1e}")
print("\n[2b] circulation geometry: single complex mode (c1=0.6), plane of S vs span(Re phi, Im phi)")
C=np.diag([0.6,0,0]); As=Astate(C); s,V=eig(As)
for k in np.argsort(abs(s))[::2][:3]:
    z0=V[:,k].real; t=np.linspace(0,0.5*T1,20001); x,v,a=trajectory(C,z0,t)
    Sxv=trap(x[:,:,None]*v[:,None,:],t); S=(Sxv-Sxv.T)/2
    U,sv,_=np.linalg.svd(S); P1=U[:,:2]
    Q,_=np.linalg.qr(np.c_[V[:n,k].real,V[:n,k].imag])
    ang=np.degrees(np.arccos(np.clip(np.linalg.svd(P1.T@Q)[1],-1,1)))
    print(f"  mode |s|={abs(s[k]):.3f}: singular values of S {sv/sv[0]}, principal angles to modal plane (deg) {ang}")
print("  classical (Rayleigh) single mode: |S|/|Sx| =",end=" ")
C=rayleigh(0.1); s,V=eig(Astate(C)); k=np.argsort(abs(s))[0]; x,v,a=trajectory(C,V[:,k].real,t)
Sxv=trap(x[:,:,None]*v[:,None,:],t); print(np.linalg.norm(Sxv-Sxv.T)/2/np.linalg.norm(trap(x[:,:,None]*x[:,None,:],t)))
