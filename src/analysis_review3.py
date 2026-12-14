import numpy as np, pandas as pd
from analysis_review import ev, REF, RES
ref=ev(*REF); mref=ref['area']+REF[2]*REF[1]*2.0
print("reference metal-sheet area %.2f m2 (absorber %.2f + fins %.2f)"%(mref,ref['area'],REF[2]*REF[1]*2.0))
rows=[]
for lw in np.arange(1.0,5.01,0.1):
    A=2.0*(2.0/lw)
    for d2 in np.arange(0.03,0.2001,0.01):
        for nf in range(0,61,2):
            m=A+nf*d2*2.0
            if abs(m-mref)/mref<0.03:
                e=ev(lw,d2,nf); rows.append((lw,d2,nf,m,A,e['Tout'],e['eta'],e['IP']))
g=pd.DataFrame(rows,columns=['LW','D2','nf','metal','area','Tout','eta','IP']); f=g[(g.Tout>=50)&(g.Tout<=75)]
print("designs within +-3%% metal: %d, feasible %d"%(len(g),len(f)))
print("best eta:",f.loc[f.eta.idxmax()].round(3).to_dict()); print("best IP:",f.loc[f.IP.idxmax()].round(3).to_dict())
print("ref: eta %.2f IP %.1f Tout %.1f"%(ref['eta'],ref['IP'],ref['Tout']))
f.to_csv(RES/"equal_metal_scan.csv",index=False)
# nondominated feasible at equal metal
e,i=f.eta.values,f.IP.values
nd=[k for k in range(len(f)) if not any((e[j]>=e[k] and i[j]>=i[k] and (e[j]>e[k] or i[j]>i[k])) for j in range(len(f)) if j!=k)]
print(f.iloc[nd].sort_values('eta').round(3).to_string(index=False))
