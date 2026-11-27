"""SOD-theory, Sec. 4.2 / Fig. 2(c): circulation-index proxy. Uses the 300 white-noise cases of t7 (figdata_A.npz['t7'],
   150 per damping class, worst mode per case). Prints log-log slope, log-log correlation, and the median ratios
   e/(kappa zeta)^2 (classical) and e/(kappa zeta) (non-classical) quoted in the text."""
import numpy as np
t7=np.load('figdata_A.npz')['t7']
for k,name in [(0,'classical'),(1,'non-classical')]:
    m=t7[:,0]==k; e=np.array([abs(t7[m][i:i+3,1]).max() for i in range(0,m.sum(),3)]); kz=(t7[m,3]*t7[m,4])[::3]
    p=np.polyfit(np.log(kz),np.log(e),1); r=np.corrcoef(np.log(kz),np.log(e))[0,1]
    ratio=e/kz**2 if k==0 else e/kz
    print(f"{name:14s} cases={len(e)}  slope={p[0]:.2f}  intercept exp={np.exp(p[1]):.2f}  loglog corr={r:.2f}  "
          f"median ratio={np.median(ratio):.2f}  (5-95%: {np.percentile(ratio,5):.2f}-{np.percentile(ratio,95):.2f})")
