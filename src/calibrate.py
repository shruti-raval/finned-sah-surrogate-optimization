import numpy as np, json
from scipy.optimize import least_squares
from thermal_model import FixedProperties, DesignVariables, OperatingConditions
from solver import solve_sah
from performance import thermal_efficiency, exergy_metrics
D=[(1,.11,60,42.98,57.84,1716.98),(3,.11,30,43.90,62.18,569.49),(5,.11,60,48.52,66.18,936.26),
(3,.2,0,33.10,32.55,588.87),(1,.2,30,36.75,56.37,1740.64),(5,.02,30,76.36,36.48,928.92),
(3,.02,0,61.21,28.82,573.09),(5,.2,30,40.73,67.01,953.19),(1,.11,0,36.08,28.44,1763.34),
(3,.2,60,38.91,72.27,572.87),(3,.02,60,73.79,43.84,551.96),(1,.02,30,65.25,33.46,1701.36),
(5,.11,0,38.80,30.44,975.89),(2,.03,24,61.16,44.73,1171.0)]
oc=OperatingConditions()
def sim(kh,Cd,pts):
    p=FixedProperties(); p.kh=kh; p.Cd=Cd; out=[]
    for lw,d2,nf,*_ in pts:
        r=solve_sah(p,DesignVariables(lw,d2,nf),oc,N=50,max_outer=40)
        eta=thermal_efficiency(r['mdot'],p.C_air,r['T_out_K'],oc.Tamb_K,r['L'],r['W'],oc.G)*100
        out.append((r['T_out_C'],eta,r['mdot'],r['L'],r['W'],r['T_out_K']))
    return out
def IPs(sims,ta):
    p=FixedProperties()
    return np.array([exergy_metrics(m,p.C_air,Tk,oc.Tamb_K,oc.Tamb_K,L,W,oc.G,tau_alpha=ta)['IP'] for (_,_,m,L,W,Tk) in sims])
def fit(pts):
    t=np.array([x[3:5] for x in pts])
    f=lambda q:((np.array([s[:2] for s in sim(q[0],q[1],pts)])-t)/t).ravel()
    r=least_squares(f,[0.7,0.7],bounds=([0.3,0.2],[2,1.2]),diff_step=0.03,max_nfev=40)
    s=sim(r.x[0],r.x[1],pts)
    ipt=np.array([x[5] for x in pts]); m=np.array([x[0]<=3 for x in pts])
    g=lambda ta:(IPs([si for si,k in zip(s,m) if k],ta[0])-ipt[m])/ipt[m]
    ra=least_squares(g,[0.6],bounds=([0.2],[1.0]),diff_step=0.03)
    return r.x[0],r.x[1],ra.x[0]
def report(kh,Cd,ta,pts):
    s=sim(kh,Cd,pts); t=np.array([x[3:] for x in pts]); ip=IPs(s,ta)
    o=np.c_[[x[0] for x in s],[x[1] for x in s],ip]; return 100*(o-t)/t,o
if __name__=='__main__':
    tr=[D[i] for i in (0,1,2,3,4,5,6,7,8,9)]; te=[D[i] for i in (10,11,12,13)]
    kh,Cd,ta=fit(tr); print('train-fit',kh,Cd,ta)
    e,_=report(kh,Cd,ta,te); print('holdout err %',e.round(1)); print('holdout mean abs',np.abs(e).mean(0).round(1))
    kh,Cd,ta=fit(D); print('final',kh,Cd,ta)
    e,o=report(kh,Cd,ta,D)
    for x,ee in zip(D,e): print(x[:3],ee.round(1))
    m=np.array([x[0]<=3 for x in D])
    print('mean abs all',np.abs(e).mean(0).round(1),'LW<=3',np.abs(e[m]).mean(0).round(1),'LW=5',np.abs(e[~m]).mean(0).round(1))
    json.dump({'kh':kh,'Cd':Cd,'ta':ta},open('calib_params.json','w'))
