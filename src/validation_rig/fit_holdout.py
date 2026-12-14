import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)   # use the rig copies of thermal_model/solver in this folder
import numpy as np
from scipy.optimize import least_squares
exec(open(os.path.join(HERE, 'fit3.py')).read().split("Is=[700")[0])
def errs(x,Is,tilts=(45.,60.)):
    ta,kh,Cd=x; out=[]
    for tilt in tilts:
        for I in Is:
            dTf,mf,dTab=fak(I); r=run(I,ta,kh,Cd,tilt)
            out.append(((r['mdot']-mf)/mf,(r['T_out_K']-Ta-dTf)/dTf,(np.mean(r['Tabs_arr'])-Ta-dTab)/dTab))
    return np.array(out)
full=[0.6116294,0.26940739,0.05200677]
E=errs(full,[700,800,900,1000]); print("full fit mean abs rel err  m, dT, dTab:",np.abs(E).mean(0).round(3),"rms all",np.sqrt((E**2).mean()).round(3))
r=least_squares(lambda x: errs(x,[700,1000]).ravel(),[0.6,0.3,0.05],bounds=([0.3,0.05,0.005],[0.9,2.0,1.5]),diff_step=0.03)
print("fit on 700,1000:",r.x.round(4)); Eh=errs(r.x,[800,900]); print("hold-out 800,900 mean abs rel err m,dT,dTab:",np.abs(Eh).mean(0).round(3),"rms",np.sqrt((Eh**2).mean()).round(3))
# effective h after calibration
k=0.0263;nu=1.57e-5;al=2.2e-5
for I in (700,900,1000):
    ta,kh,Cd=full; dTf,mf,dTab=fak(I); rr=run(I,ta,kh,Cd,45.)
    To=rr['T_out_K']; Tab=np.mean(rr['Tabs_arr']); Tf=0.75*To+0.25*Ta; h=rr['mdot']*1006*(To-Ta)/(Wd*L*(Tab-Tf))
    Tab_f=Ta+dTab; To_f=Ta+dTf; Tf_f=0.75*To_f+0.25*Ta; Ra=9.81/Tf_f*(Tab_f-Tf_f)*L**3/(nu*al); hF=0.853*(Ra*np.cos(np.radians(45)))**0.243*k/L
    print(I,"h model %.2f  h Fakoor-Nu %.2f"%(h,hF))
