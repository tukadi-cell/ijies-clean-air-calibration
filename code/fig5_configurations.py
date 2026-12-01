# Gbr. 2: konfigurasi lapisan keputusan pada holdout (R78), hitam-putih, 2 x 2 panel, satu kolom
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, pandas as pd, numpy as np
plt.rcParams.update({'font.family':'Liberation Serif','font.size':7,'axes.linewidth':0.6,'xtick.major.width':0.6,'ytick.major.width':0.6})
F='/mnt/user-data/uploads/1. Tukadi_ITS/3. FUSI DATA/1. Data0410/hasil_bg_global_pseudo_perrekaman/riset_lanjutan_R78/R78_summary_for_paper.csv'
d=pd.read_csv(F); d=d[(d.data=='holdout')&(d.policy=='DM v3 (IF+MD+FA)')].set_index('config')
C=['A','S','B','S+B','C','D','S+D']
P=[('Missed leaks s=1, camera dead','(a) Missed leak frames,\ncamera failure','{:.0f}'),
   ('Flam→nonflam s=1 (sum)','(b) Flammable-to-non-flammable\nerrors, nine faults','{:.0f}'),
   ('Healthy alerts (%)','(c) Maintenance alerts,\nhealthy frames (%)','{:.1f}'),
   ('Mean cost area, C_esc=1','(d) Mean cost area,\nnine faults','{:.3f}')]
fig,axs=plt.subplots(2,2,figsize=(8.15/2.54,7.0/2.54),gridspec_kw={'hspace':0.62,'wspace':0.28})
for ax,(col,ttl,fmt) in zip(axs.flat,P):
    v=d.loc[C,col].to_numpy(float); x=np.arange(len(C))
    ax.bar(x,v,0.7,color=['black' if c=='S+B' else '0.65' for c in C],edgecolor='black',lw=0.4)
    top=v.max()*(1.32 if '3f' in fmt else 1.22) if v.max()>0 else 1
    rot=90 if '3f' in fmt else 0
    for xi,vi,c in zip(x,v,C): ax.text(xi,vi+top*0.02,fmt.format(vi),ha='center',va='bottom',fontsize=5.2,rotation=rot,weight='bold' if c=='S+B' else 'normal')
    ax.set_ylim(0,top); ax.set_xticks(x); ax.set_xticklabels(C,fontsize=6.3); ax.tick_params(axis='y',labelsize=6.3,length=2); ax.tick_params(axis='x',length=0)
    ax.set_title(ttl,fontsize=6.8,pad=3); ax.grid(axis='y',color='0.88',lw=0.4); ax.set_axisbelow(True)
    for s in ('top','right'): ax.spines[s].set_visible(False)
fig.savefig('fig_r78_bw.png',dpi=600,bbox_inches='tight',pad_inches=0.02)
