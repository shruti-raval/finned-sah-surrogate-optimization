import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)   # use the rig copies of thermal_model/solver in this folder
import numpy as np
from thermal_model import FixedProperties, DesignVariables, OperatingConditions
from solver import solve_sah
L,Wd,H=2.0,0.9,0.055; Dh=2*H*Wd/(H+Wd)
Ta=300.0
def fak(I):
    dT=-0.0001*I**2+0.2561*I-92.444; G=0.2091*I-102.32
    V=G*Ta*1.57e-5/(dT*Dh); return dT,1.1774*V*H*Wd, -0.003*I**2+0.6326*I-234.62
print("I   dT_Fak dT_mod   Tabs-Ta_Fak Tabs-Ta_mod  eta_Fak eta_mod  (prescribed measured mdot, tilt 45)")
for kh in (0.674,1.0):
  for hf,lab in ((0.01,'hf=1cm'),):
    print('kh',kh,lab)
    for I in (600,700,800,900,1000):
        dTf,mf,dTab=fak(I)
        p=FixedProperties(D1=0.02,delta_g=0.004,k_f=50.0,delta_abs=0.001,kh=kh); p.hf=hf; p.W_override=Wd; p.mdot_fixed=mf
        r=solve_sah(p,DesignVariables(L/Wd,H,46),OperatingConditions(G=float(I),Tamb_C=Ta-273.15,theta_deg=45.,Wv=3.0),N=60)
        dTm=r['T_out_K']-Ta; Tab=np.mean(r['Tabs_arr'])-Ta
        print(f"{I:4d} {dTf:6.1f} {dTm:6.1f}   {dTab:6.1f} {Tab:6.1f}   {mf*1006*dTf/(I*L*Wd)*100:5.1f} {mf*1006*dTm/(I*L*Wd)*100:5.1f}")
