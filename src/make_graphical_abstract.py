from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
R=str(ROOT / "results") + "/"
plt.rcParams.update({'font.family':'Liberation Sans','font.size':13})
NAVY='#1F3A5F'; BL='#0072B2'; OR='#E69F00'; GR='#009E73'; RD='#D55E00'; GY='#555555'
fig=plt.figure(figsize=(14,5.6),dpi=250)
fig.patch.set_facecolor('white')
L,Rm,B,T=0.05,0.985,0.17,0.86
ax_a=fig.add_axes([L,0.08,0.21,0.78]); ax_b=fig.add_axes([0.335,B,0.20,T-B])
ax_c=fig.add_axes([0.605,B,0.19,T-B]); ax_d=fig.add_axes([0.865,B,0.115,T-B])
def lab(ax,t,x=-0.02):
    bb=ax.get_position(); fig.text(bb.x0+x*bb.width,0.925,t,fontsize=17,fontweight='bold',color=NAVY,va='bottom')
# (a) workflow
ax=ax_a; ax.axis('off'); ax.set_xlim(0,1); ax.set_ylim(-0.01,1.03)
steps=[('Experiment-anchored model','thermal efficiency · outlet temp. · exergy'),
       ('Sampled design data','LHS: aspect ratio · duct height · fins\n(+ irradiance, ambient temp.)'),
       ('Kriging surrogate','test R² ≥ 0.99'),
       ('NSGA-II search','efficiency vs. improvement potential'),
       ('Verified Pareto designs','all feasible in full physical model')]
cols=['#DCEAF7','#DCEAF7','#FDEBC8','#FDEBC8','#D8F0E6']
h=0.150; gap=0.045; y0=1.0-h
for i,(t,s) in enumerate(steps):
    y=y0-i*(h+gap)
    ax.add_patch(FancyBboxPatch((0.02,y),0.96,h,boxstyle='round,pad=0.005,rounding_size=0.025',fc=cols[i],ec=NAVY,lw=1.3))
    ax.text(0.5,y+h*0.68,t,ha='center',va='center',fontsize=13.5,fontweight='bold',color=NAVY)
    ax.text(0.5,y+h*0.30,s,ha='center',va='center',fontsize=10.2,color='#222222',linespacing=1.15)
    if i<len(steps)-1:
        ax.add_patch(FancyArrowPatch((0.5,y-0.004),(0.5,y-gap+0.004),arrowstyle='-|>',mutation_scale=16,color=NAVY,lw=1.8))
lab(ax,'(a)  Framework',x=0.0)
# (b) Pareto
p=pd.read_csv(R+'pareto_front_solver_nd.csv').sort_values('eta'); ax=ax_b
ax.plot(p.eta,p.IP,color=BL,lw=3,label='Pareto front')
ax.scatter([14.9],[1555.6],marker='*',s=330,color=RD,zorder=5,edgecolor='k',lw=0.6,label='Reference design')
ax.scatter([18.7],[1548],marker='D',s=90,color=GR,zorder=5,edgecolor='k',lw=0.6,label='Equal-metal design')
ax.annotate('',xy=(18.1,1548),xytext=(15.7,1548),arrowprops=dict(arrowstyle='-|>',color=GR,lw=2.2))
ax.text(16.9,1700,'+3.8 points η\nat equal IP, metal',color=GR,fontsize=11.5,fontweight='bold',va='bottom',ha='center')
ax.set_xlabel('Thermal efficiency (%)'); ax.set_ylabel('Improvement potential (W)')
ax.set_xlim(5,38); ax.set_ylim(0,2300); ax.legend(loc='lower left',fontsize=10.5,frameon=False)
lab(ax,'(b)  Trade-off front')
# (c) conditions
d=pd.read_csv(R+'pareto_fronts_by_condition_solver_nd.csv'); ax=ax_c
spec=[('cool_overcast','600 W/m², 18 °C',BL),('mild_variable','750 W/m², 30 °C',OR),('baseline','900 W/m², 25 °C',GR),('hot_clear','1000 W/m², 35 °C',RD)]
print(d.condition.unique())
for k,l,c in spec:
    s=d[d.condition==k].sort_values('eta'); ax.plot(s.eta,s.IP,color=c,lw=2.6,label=l)
ax.set_xlabel('Thermal efficiency (%)'); ax.set_ylabel('Improvement potential (W)')
ax.set_ylim(0,3300); ax.legend(loc='upper left',fontsize=10,frameon=False,title='Irradiance, ambient',title_fontsize=10.5,ncol=2,columnspacing=0.8,handlelength=1.2)
lab(ax,'(c)  Four operating conditions')
# (d) Sobol
s=pd.read_csv(R+'sobol_main.csv'); ax=ax_d
vars_=['LW_ratio','D2','n_fins']; names=['Aspect\nratio','Duct\nheight','Fin\ncount']
x=np.arange(3); w=0.38
for j,(o,c,l) in enumerate([('eta_en',BL,'Efficiency'),('IP',OR,'IP')]):
    v=[s[(s.output==o)&(s.variable==q)].ST.values[0] for q in vars_]
    e=[s[(s.output==o)&(s.variable==q)].ST_conf.values[0] for q in vars_]
    ax.bar(x+(j-0.5)*w,v,w,yerr=e,color=c,label=l,capsize=3,ec='k',lw=0.5)
ax.set_xticks(x); ax.set_xticklabels(names,fontsize=11); ax.set_ylabel('Sobol total-order index')
ax.set_ylim(0,1.38); ax.legend(loc='upper right',fontsize=10.5,frameon=False)
lab(ax,'(d)  Sensitivity')
for a in (ax_b,ax_c,ax_d):
    a.spines[['top','right']].set_visible(False); a.tick_params(labelsize=11.5); a.grid(alpha=0.25)
fig.text(0.5,0.015,'Surrogate-assisted multi-objective thermo-exergetic optimization of a finned solar air heater',ha='center',fontsize=14.5,color=NAVY,fontweight='bold')
fig.savefig(str(ROOT / 'figures' / 'graphical_abstract.png'),dpi=250,facecolor='white')
from PIL import Image; print(Image.open(str(ROOT / 'figures' / 'graphical_abstract.png')).size)
