"""Additional analyses for the revised paper (reviewer points 2-5, 7).
Run after verify_fronts.py."""
from pathlib import Path
import numpy as np, pandas as pd
from dataclasses import replace
from scipy.stats import spearmanr
from thermal_model import (FixedProperties, DesignVariables, OperatingConditions,
                           fin_channel_friction_coeff)
from solver import solve_sah
from performance import thermal_efficiency, exergy_metrics
ROOT = Path(__file__).resolve().parents[1]; RES = ROOT/"results"
REF = (1.28, 0.067, 49)
OC = OperatingConditions(G=900.0, Tamb_C=25.0, theta_deg=30.0, Wv=5.0)

def ev(lw, d2, nf, props=None, oc=OC):
    props = props or FixedProperties()
    r = solve_sah(props, DesignVariables(lw, d2, int(round(nf))), oc)
    eta = thermal_efficiency(r["mdot"], props.C_air, r["T_out_K"], oc.Tamb_K, r["L"], r["W"], oc.G)
    ex = exergy_metrics(r["mdot"], props.C_air, r["T_out_K"], oc.Tamb_K, oc.Tamb_K, r["L"], r["W"], oc.G,
                        tau_alpha=ex_ta(props))
    return dict(Tout=r["T_out_C"], eta=100*eta, IP=ex["IP"], eta_ex=100*ex["eta_ex"], mdot=r["mdot"],
                L=r["L"], W=r["W"], area=r["L"]*r["W"], Tf_mean=r["T_fluid_mean_K"])
def ex_ta(props): return getattr(props, "ta_ex", 0.611629)

def friction_share(lw, d2, nf, props, oc=OC):
    """dp_fin / dp_buoy for the fin channels (laminar fully-developed estimate; indicator only)."""
    r = solve_sah(props, DesignVariables(lw, d2, int(round(nf))), oc)
    L, W = r["L"], r["W"]; rho = props.rho_air; mu = rho*props.nu_air
    b = (W - nf*props.delta_f)/(nf+1); a = min(b, d2)/max(b, d2); Dh = 2*b*d2/(b+d2)
    A_ch = (nf+1)*b*d2; v = r["mdot"]/(rho*A_ch)
    f_Re = fin_channel_friction_coeff(a)
    dp_f = f_Re*mu*v*L/(2*Dh**2)           # f = fRe/Re, dp = f (L/Dh) rho v^2/2
    dp_b = rho*9.81*L*np.sin(oc.theta_rad)*(r["T_fluid_mean_K"]-oc.Tamb_K)/oc.Tamb_K
    return dp_f, dp_b, dp_f/dp_b, v

if __name__ == "__main__":
    P = FixedProperties()
    nd = pd.read_csv(RES/"pareto_front_solver_nd.csv")
    ref = ev(*REF); print("REF", {k: round(v,3) for k,v in ref.items()})
    # --- 1. equal-area comparison -------------------------------------------------
    print("\n[1] equal-area / per-area metrics")
    nd["IP_per_m2"] = nd.IP/nd.area
    print("front IP/area range", nd.IP_per_m2.min().round(1), nd.IP_per_m2.max().round(1), "ref", round(ref['IP']/ref['area'],1))
    sel = nd[(nd.area-ref['area']).abs() < 0.15*ref['area']]
    print(sel[['LW_ratio','D2','n_fins','Tout','eta','IP','area']].round(3).to_string())
    # same-area search: scan fin count and duct height at LW giving ref area
    lw_eq = 2.0/(ref['area']/2.0)
    best=None; rows=[]
    for d2 in np.linspace(0.05,0.2,16):
        for nf in range(0,61,5):
            e=ev(lw_eq,d2,nf); rows.append((d2,nf,e['Tout'],e['eta'],e['IP']))
    g=pd.DataFrame(rows,columns=['D2','nf','Tout','eta','IP']); g=g[(g.Tout>=50)&(g.Tout<=75)]
    print("equal area (%.3f m2, LW=%.3f): feasible designs %d; max eta %.2f at"%(ref['area'],lw_eq,len(g),g.eta.max()), g.loc[g.eta.idxmax(),['D2','nf']].tolist(),
          " max IP %.1f"%g.IP.max(), " ref eta %.2f IP %.1f Tout %.1f"%(ref['eta'],ref['IP'],ref['Tout']))
    g.to_csv(RES/"equal_area_scan.csv",index=False)
    # --- 2. friction share --------------------------------------------------------
    print("\n[2] friction share dp_fin/dp_buoy (indicator) along the front and reference")
    fs=[friction_share(r.LW_ratio,r.D2,r.n_fins,P) for r in nd.itertuples()]
    nd['fric_share_pct']=[100*x[2] for x in fs]; nd['v_ms']=[x[3] for x in fs]
    print("front max friction share %.3f %%, median %.3f %%, v range %.3f-%.3f m/s"%(nd.fric_share_pct.max(),nd.fric_share_pct.median(),nd.v_ms.min(),nd.v_ms.max()))
    print("reference friction share %.3f %%"%(100*friction_share(*REF,P)[2]))
    nd.to_csv(RES/"pareto_front_solver_nd_extra.csv",index=False)
