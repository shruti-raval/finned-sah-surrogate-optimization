import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)   # use the rig copies of thermal_model/solver in this folder
import numpy as np
from thermal_model import FixedProperties, DesignVariables, OperatingConditions
from solver import solve_sah
L,Wd,H=2.0,0.9,0.055; Dh=2*H*Wd/(H+Wd); Ta=300.0; k=0.0263; nu=1.57e-5; al=2.2e-5
def fak(I):
    dT=-0.0001*I**2+0.2561*I-92.444; G=0.2091*I-102.32
    V=G*Ta*1.57e-5/(dT*Dh); return dT,1.1774*V*H*Wd
print("Heat-transfer check: effective h = m cp (To-Ti)/(A (Tab-Tf)); Fakoor Nu=0.853(Ra cos th)^0.243, Nu=hL/k; prescribed mdot, 45 deg")
print(" I   h_Fak(Eq8 at their Tab,Tf)  h_model(kh=0.674)  h_model(kh=1)")
for I in (700,800,900,1000):
    dT,mf=fak(I)
    out=[]
    for kh in (0.674,1.0):
        p=FixedProperties(D1=0.02,delta_g=0.004,k_f=50.0,delta_abs=0.001,kh=kh); p.hf=0.01; p.W_override=Wd; p.mdot_fixed=mf
        r=solve_sah(p,DesignVariables(L/Wd,H,46),OperatingConditions(G=float(I),Tamb_C=Ta-273.15,theta_deg=45.,Wv=3.0),N=40)
        To=r['T_out_K']; Tab=np.mean(r['Tabs_arr']); Tf=0.75*To+0.25*Ta
        h=mf*1006*(To-Ta)/(Wd*L*(Tab-Tf)); out.append(h)
    # Fakoor's own h from their Nu corr at their Tab,Tf
    Tab_f=Ta+(-0.0003*I**2+0.6326*I-234.62); To_f=Ta+dT; Tf_f=0.75*To_f+0.25*Ta
    Ra=9.81/Tf_f*(Tab_f-Tf_f)*L**3/(nu*al)
    Nu=0.853*(Ra*np.cos(np.radians(45)))**0.243; hF=Nu*k/L
    print(f"{I:5d}  {hF:5.2f} (Ra={Ra:.2e})   {out[0]:5.2f}   {out[1]:5.2f}")
