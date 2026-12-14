import numpy as np
rho,mu,k,Pr,cp,g=1.18,1.85e-5,0.0263,0.707,1006.,9.81
nu=mu/rho
Ta=297.0; beta=1/Ta
def ryan(H,s,q,w=1.0):
    Ra=rho**2*g*beta*q*H**4*Pr/(k*mu**2)
    Re=0.0348*Ra**0.459*(s/H)**0.756*(H/1.0)**-0.480
    eta=0.00292*Ra**0.189*(s/H)**0.0594*(H/1.0)**-0.411
    m=Re*mu*w          # Re = rho v s/mu, m=rho v s w
    dTout=eta*q*H*w/(m*cp)
    return m,eta,dTout
print(" H    s    q    m(kg/s)  eta   dTout   K_impl  Cd_impl  fric/(K)")
rows=[]
for H in (1.027,2.07):
  for s in (0.02,0.04,0.06,0.08,0.10):
    for q in (300,600,1000):
      m,eta,dT=ryan(H,s,q)
      v=m/(rho*s*1.0)
      dp=rho*g*H*(0.5*dT)/Ta
      K=2*dp/(rho*v**2)
      Kf=24*nu*H/(v*s**2)      # laminar parallel-plate friction coefficient (fully dev.)
      rows.append((H,s,q,m,eta,dT,K,Kf))
      print(f"{H:5.3f} {s:.2f} {q:5d} {m:.4f} {eta:.3f} {dT:6.1f} {K:7.1f} {np.sqrt(2/K):6.2f} {Kf:7.1f}")
