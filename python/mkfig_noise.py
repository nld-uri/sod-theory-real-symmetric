"""Fig. (SOD-theory): frequency error vs measurement noise, 3-DOF linear free decay, windows of 3T_1,
   30 ICs per point, at 60 and 150 samples per shortest period. Data: figdata_noise.npz['A'], SG column from figdata_noise_sgt.npz (t36_sg_tuned.py)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import plotprefs as pp
pp.apply_preferences(sizes=(10,9,8)); c=pp.MATLAB
A=np.load('figdata_noise.npz')['A'].copy()
G=np.load('figdata_noise_sgt.npz')['A']; assert np.allclose(G[:,:2],A[:,:2]); A[:,3]=G[:,3]   # SG tuned to the band (t36)
labs=['SOD (central diff.)','SOD (Savitzky--Golay, tuned)','symmetric correction','lagged SOD','lagged + correction']
sty=[('-','o',c['blue']),('-','s',c['orange']),('--','^',c['darkgreen']),('-','D',c['plum']),(':','v',c['darkred'])]
print(pp.cvd_check([s[2] for s in sty]))
fig,ax=plt.subplots(1,2,figsize=(7.2,3.3),sharey=True)
for k,spp in enumerate([60,150]):
    m=A[:,0]==spp; nl=A[m,1]; x=np.where(nl==0,5e-5,nl)
    for j,(ls,mk,col) in enumerate(sty):
        ax[k].loglog(x,A[m,2+j],ls=ls,marker=mk,ms=3,color=col,lw=1.1,label=labs[j])
    ax[k].axvline(7e-5,color='k',lw=0.4); ax[k].text(4.9e-5,1.5,'no\nnoise',fontsize=7,ha='center')
    ax[k].set_xlabel('noise / channel RMS'); ax[k].set_title(f'{spp} samples per shortest period',fontsize=9)
ax[0].set_ylabel('median worst-mode error'); ax[0].set_ylim(5e-4,5); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=7,loc='lower center',ncol=5)
for k,l in enumerate('ab'): ax[k].text(0.9,0.06,f'({l})',transform=ax[k].transAxes)
pp.latexify(fig); fig.tight_layout(rect=(0,0.08,1,1)); fig.savefig('../figures/fig_noise.pdf')
# subset and compress the embedded Computer Modern fonts (200 kB -> 24 kB; rendering unchanged)
import subprocess, os, shutil
subprocess.run(['gs','-q','-dNOPAUSE','-dBATCH','-sDEVICE=pdfwrite','-dCompatibilityLevel=1.5','-dPDFSETTINGS=/prepress',
                '-dSubsetFonts=true','-dCompressFonts=true','-sOutputFile=../figures/fig_noise_s.pdf','../figures/fig_noise.pdf'],check=True)
shutil.move('../figures/fig_noise_s.pdf','../figures/fig_noise.pdf')
