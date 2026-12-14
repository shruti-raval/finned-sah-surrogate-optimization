import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)   # use the rig copies of thermal_model/solver in this folder
import numpy as np
from thermal_model import FixedProperties, DesignVariables, OperatingConditions
from solver import solve_sah
from performance import thermal_efficiency
L,Wd,H=2.0,0.9,0.055
Dh=2*H*Wd/(H+Wd)
def fak(I,Ta):
    dT=-0.0001*I**2+0.2561*I-92.444
    G=0.2091*I-102.32
    V=G*Ta*1.57e-5/(dT*Dh)
    return dT, 1.1774*V*H*Wd
rows=[]
WV=float(sys.argv[1]); CD=float(sys.argv[2])
for tilt,lab in [(45,'45 deg from vertical'),(60,'30 deg from vertical')]:
  for Ta_C in (27.0,32.0):
    for I in (600,700,800,900):
        Ta=Ta_C+273.15
        props=FixedProperties(Cd=CD, D1=0.02, delta_g=0.004, k_f=50.0, delta_f=0.001, delta_abs=0.001)
        props.hf=0.01; props.W_override=Wd
        dv=DesignVariables(LW_ratio=L/Wd, D2=H, n_fins=46)
        oc=OperatingConditions(G=float(I),Tamb_C=Ta_C,theta_deg=float(tilt),Wv=WV)
        r=solve_sah(props,dv,oc,N=60)
        dTm=r['T_out_K']-Ta
        eta=r['mdot']*1006*dTm/(I*L*Wd)
        dTf,mf=fak(I,Ta)
        etaf=mf*1006*dTf/(I*L*Wd)
        rows.append((lab,Ta_C,I,dTm,dTf,r['mdot'],mf,eta*100,etaf*100))
print("tilt | Ta | I | dT_model | dT_Fak | mdot_model | mdot_Fak | eta_model% | eta_Fak%")
for r in rows: print(f"{r[0][:2]} {r[1]:.0f} {r[2]:4d}  {r[3]:6.1f} {r[4]:6.1f}  {r[5]:.4f} {r[6]:.4f}  {r[7]:5.1f} {r[8]:5.1f}")
