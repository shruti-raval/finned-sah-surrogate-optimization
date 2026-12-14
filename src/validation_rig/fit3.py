import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)   # use the rig copies of thermal_model/solver in this folder
import numpy as np
from scipy.optimize import least_squares
from thermal_model import FixedProperties, DesignVariables, OperatingConditions
from solver import solve_sah
L,Wd,H=2.0,0.9,0.055; Dh=2*H*Wd/(H+Wd); Ta=300.0
def fak(I):
    dT=-0.0001*I**2+0.2561*I-92.444; G=0.2091*I-102.32
    V=G*Ta*1.57e-5/(dT*Dh); return dT,1.1774*V*H*Wd, -0.0003*I**2+0.6326*I-234.62
def run(I,ta,kh,Cd,tilt):
    p=FixedProperties(D1=0.02,delta_g=0.004,k_f=50.0,delta_abs=0.001,kh=kh,Cd=Cd,alpha_abs=min(ta/0.9,1.0)); p.hf=0.01; p.W_override=Wd
    return solve_sah(p,DesignVariables(L/Wd,H,46),OperatingConditions(G=float(I),Tamb_C=Ta-273.15,theta_deg=tilt,Wv=3.0),N=40)
Is=[700,800,900,1000]
def res(x,verbose=False):
    ta,kh,Cd=x; out=[]
    for tilt in (45.,60.):
      for I in Is:
        dTf,mf,dTab=fak(I); r=run(I,ta,kh,Cd,tilt)
        e=[(r['mdot']-mf)/mf,(r['T_out_K']-Ta-dTf)/dTf,(np.mean(r['Tabs_arr'])-Ta-dTab)/dTab]
        out+=e
        if verbose: print(f"tilt{tilt:.0f} I={I} m {r['mdot']:.4f}/{mf:.4f}  dT {r['T_out_K']-Ta:5.1f}/{dTf:5.1f}  dTab {np.mean(r['Tabs_arr'])-Ta:5.1f}/{dTab:5.1f}  eta {r['mdot']*1006*(r['T_out_K']-Ta)/(I*L*Wd)*100:4.1f}/{mf*1006*dTf/(I*L*Wd)*100:4.1f}")
    return out
best=None
for x0 in ([0.6,0.4,0.05],[0.5,0.3,0.1],[0.7,0.6,0.03]):
    r=least_squares(res,x0,bounds=([0.3,0.05,0.005],[0.9,2.0,1.5]),diff_step=0.03)
    print(x0,'->',r.x,'rms',np.sqrt(np.mean(np.square(r.fun))))
    if best is None or r.cost<best.cost: best=r
print('BEST',best.x); res(best.x,True)
