import numpy as np, pandas as pd, sys
from scipy.stats import spearmanr
from thermal_model import FixedProperties, DesignVariables, OperatingConditions
from analysis_review import ev, REF, OC, RES, friction_share
from solver import solve_sah
P = FixedProperties()
nd = pd.read_csv(RES/"pareto_front_solver_nd.csv")
# --- A. bound check: does the optimum stay at the D2 / n_fins bounds? equal area
print("[A] equal-area scan with extended bounds (LW=1.28, area 3.125 m2)")
rows=[]
for d2 in np.arange(0.05,0.3001,0.025):
    for nf in list(range(0,121,10)):
        e=ev(1.28,d2,nf); rows.append((d2,nf,e['Tout'],e['eta'],e['IP']))
g=pd.DataFrame(rows,columns=['D2','nf','Tout','eta','IP']); gf=g[(g.Tout>=50)&(g.Tout<=75)]
print(gf.sort_values('eta',ascending=False).head(6).round(2).to_string(index=False))
print("feasible max eta by nf (D2 free):"); print(gf.groupby('nf').eta.max().round(2).to_string())
print("feasible max eta by D2 (nf free):"); print(gf.groupby('D2').eta.max().round(2).to_string())
g.to_csv(RES/"equal_area_extended_scan.csv",index=False)
# --- B. robustness to calibration
print("\n[B] robustness of the front to the flow/heat-transfer calibration")
sets={'anchored (Cd=0.052,kh=0.269)':dict(),
      'flow x3 (Cd=0.156)':dict(Cd=0.156),
      'flow x10 (Cd=0.52)':dict(Cd=0.52),
      'heat transfer x2 (kh=0.539)':dict(kh=0.539),
      'Benhamza calibration (Cd=.703,kh=.674,ab=.95)':dict(Cd=0.703039,kh=0.674039,alpha_abs=0.95)}
base=None; tab=[]
for name,kw in sets.items():
    Pq=FixedProperties(**kw); Pq.ta_ex=0.5517 if 'Benhamza' in name else 0.611629
    E=[ev(r.LW_ratio,r.D2,r.n_fins,Pq) for r in nd.itertuples()]; ER=ev(*REF,Pq)
    eta=np.array([e['eta'] for e in E]); ip=np.array([e['IP'] for e in E]); to=np.array([e['Tout'] for e in E])
    if base is None: base=(eta,ip)
    rho_e=spearmanr(base[0],eta)[0]; rho_i=spearmanr(base[1],ip)[0]
    # share of front designs beating reference in both objectives
    beat=np.mean((eta>ER['eta'])&(ip>ER['IP']))
    # equal-area efficiency gain: front design with area nearest to reference
    j=np.argmin(np.abs(nd.area.values-ER['area']))
    tab.append((name,eta.min(),eta.max(),ip.min(),ip.max(),to.min(),to.max(),rho_e,rho_i,beat,ER['eta'],ER['IP'],eta[j]-ER['eta'],100*(ip[j]/ER['IP']-1)))
T=pd.DataFrame(tab,columns=['model','eta_min','eta_max','IP_min','IP_max','Tout_min','Tout_max','rho_eta','rho_IP','share_beating_ref','ref_eta','ref_IP','dEta_equalArea','dIP_equalArea_%'])
print(T.round(2).to_string(index=False)); T.to_csv(RES/"robustness_calibration.csv",index=False)
# --- C. tilt trend (qualitative check against experiments)
print("\n[C] tilt trend, reference design, G=900 on the collector plane")
for th in (15,30,45,50,60,75):
    e=ev(*REF,oc=OperatingConditions(G=900.,Tamb_C=25.,theta_deg=float(th),Wv=5.)); print(th, round(e['Tout'],1), round(e['eta'],2), round(e['mdot']*1000,2),'g/s')
# --- D. fin-channel friction at worst case
print("\n[D] designs with the largest friction share (anchored model)")
ex=pd.read_csv(RES/"pareto_front_solver_nd_extra.csv"); print(ex.sort_values('fric_share_pct',ascending=False).head(4)[['LW_ratio','D2','n_fins','eta','IP','fric_share_pct','v_ms']].round(3).to_string(index=False))
