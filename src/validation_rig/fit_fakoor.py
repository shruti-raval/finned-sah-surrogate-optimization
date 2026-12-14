import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)   # use the rig copies of thermal_model/solver in this folder
import numpy as np
from scipy.optimize import least_squares
from thermal_model import FixedProperties, DesignVariables, OperatingConditions
from solver import solve_sah
L,Wd,H=2.0,0.9,0.055; Dh=2*H*Wd/(H+Wd); Ta=300.0
def fak(I):
    dT=-0.0001*I**2+0.2561*I-92.444; G=0.2091*I-102.32
    V=G*Ta*1.57e-5/(dT*Dh); return dT,1.1774*V*H*Wd, -0.0003*I**2+0.6326*I-234.62
def run(I,ta,kh,tilt=45.,mfix=None):
    dTf,mf,dTab=fak(I)
    p=FixedProperties(D1=0.02,delta_g=0.004,k_f=50.0,delta_abs=0.001,kh=kh,alpha_abs=min(ta/0.9,1.0)); p.hf=0.01; p.W_override=Wd; p.mdot_fixed=mf
    r=solve_sah(p,DesignVariables(L/Wd,H,46),OperatingConditions(G=float(I),Tamb_C=Ta-273.15,theta_deg=tilt,Wv=3.0),N=40)
    return r['T_out_K']-Ta, np.mean(r['Tabs_arr'])-Ta, mf, dTf, dTab
Is=[600,700,800,900,1000]
def res(x):
    ta,kh=x; out=[]
    for I in Is:
        dTm,Tab,mf,dTf,dTab=run(I,ta,kh); out+= [(dTm-dTf)/dTf,(Tab-dTab)/dTab]
    return out
r=least_squares(res,[0.6,0.7],bounds=([0.3,0.1],[0.9,3.0]),diff_step=0.05)
print("fit tau_alpha,kh =",r.x, "rms rel err=",np.sqrt(np.mean(np.square(r.fun))))
ta,kh=r.x
print("I  dT_Fak dT_mod  Tab_Fak Tab_mod  eta_Fak eta_mod")
for I in Is+[500,550,1100]:
    dTm,Tab,mf,dTf,dTab=run(I,ta,kh)
    print(f"{I:5d} {dTf:6.1f} {dTm:6.1f}  {dTab:6.1f} {Tab:6.1f}  {mf*1006*dTf/(I*L*Wd)*100:5.1f} {mf*1006*dTm/(I*L*Wd)*100:5.1f}")
print("tilt 60 (30 deg from vertical), hold-out, same parameters:")
for I in (700,900):
    dTm,Tab,mf,dTf,dTab=run(I,ta,kh,tilt=60.); print(I,round(dTm,1),round(Tab,1))
