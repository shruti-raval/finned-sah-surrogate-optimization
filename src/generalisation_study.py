"""Generalisation study: direct NSGA-II on the full model for different tilt angles and collector lengths.
Objectives: maximise efficiency and IP; constraint 50 C <= Tout <= 75 C. Bounds as in the main study."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from thermal_model import FixedProperties, DesignVariables, OperatingConditions
from solver import solve_sah
from performance import thermal_efficiency, exergy_metrics
ROOT = Path(__file__).resolve().parents[1]
REF = (1.28, 0.067, 49)
def evaluate(x, L, tilt):
    P = FixedProperties(); P.L_rig = L
    oc = OperatingConditions(G=900.0, Tamb_C=25.0, theta_deg=tilt, Wv=5.0)
    r = solve_sah(P, DesignVariables(x[0], x[1], int(round(x[2]))), oc, N=40)
    eta = thermal_efficiency(r["mdot"], P.C_air, r["T_out_K"], oc.Tamb_K, r["L"], r["W"], oc.G)
    ex = exergy_metrics(r["mdot"], P.C_air, r["T_out_K"], oc.Tamb_K, oc.Tamb_K, r["L"], r["W"], oc.G)
    return r["T_out_C"], 100*eta, ex["IP"], r["L"]*r["W"]
class Prob(Problem):
    def __init__(s, L, tilt):
        super().__init__(n_var=3, n_obj=2, n_constr=2, xl=np.array([1.0,0.02,0]), xu=np.array([5.0,0.2,60]))
        s.L, s.tilt = L, tilt
    def _evaluate(s, X, out, *a, **k):
        R = np.array([evaluate(x, s.L, s.tilt) for x in X])
        out["F"] = np.column_stack([-R[:,1], -R[:,2]])
        out["G"] = np.column_stack([50.5-R[:,0], R[:,0]-75.0])
if __name__ == "__main__":
    cases = [(2.0,30),(2.0,45),(2.0,60),(1.5,30),(3.0,30)]
    summ = []; allrows=[]
    for L,tilt in cases:
        res = minimize(Prob(L,tilt), NSGA2(pop_size=80, sampling=FloatRandomSampling(), crossover=SBX(prob=0.9,eta=15),
                       mutation=PM(eta=20), eliminate_duplicates=True), ("n_gen",80), seed=7, verbose=False)
        X = res.X
        R = np.array([evaluate(x, L, tilt) for x in X])
        df = pd.DataFrame(dict(L=L, tilt=tilt, LW=X[:,0], D2=X[:,1], nf=np.round(X[:,2]).astype(int), Tout=R[:,0], eta=R[:,1], IP=R[:,2], area=R[:,3]))
        # equal-metal comparison with the reference design in the same case
        ref = evaluate(REF, L, tilt); metal = lambda lw,d2,nf: (L*L/lw) + nf*d2*L
        mref = metal(*REF)
        # equal-metal feasible search (grid) in this case
        best=None; rows=[]
        for lw in np.arange(1.0,5.01,0.25):
            for d2 in np.arange(0.03,0.2001,0.0175):
                for nf in range(0,61,4):
                    if abs(metal(lw,d2,nf)-mref)/mref < 0.05:
                        e = evaluate((lw,d2,nf), L, tilt)
                        if 50<=e[0]<=75: rows.append((lw,d2,nf)+tuple(e))
        g = pd.DataFrame(rows, columns=['LW','D2','nf','Tout','eta','IP','area'])
        # design with IP >= reference IP (-1%) and highest efficiency
        gi = g[g.IP >= 0.99*ref[2]]
        eqIP = gi.loc[gi.eta.idxmax()] if len(gi) else None
        summ.append(dict(L=L, tilt=tilt, n_front=len(df), eta_min=df.eta.min(), eta_max=df.eta.max(), IP_min=df.IP.min(), IP_max=df.IP.max(),
                         ref_Tout=ref[0], ref_eta=ref[1], ref_IP=ref[2], ref_area=ref[3], ref_metal=mref,
                         eqmetal_eqIP_eta=(eqIP.eta if eqIP is not None else np.nan), eqmetal_eqIP_Tout=(eqIP.Tout if eqIP is not None else np.nan),
                         eqmetal_eqIP_design=(f"LW={eqIP.LW:.2f} D2={eqIP.D2:.3f} nf={int(eqIP.nf)}" if eqIP is not None else ''),
                         ipper_m2_min=(df.IP/df.area).min(), ipper_m2_max=(df.IP/df.area).max(),
                         D2_at_bound=float((df.D2>0.195).mean()), nf_at_bound=float((df.nf>=59).mean())))
        allrows.append(df); print(summ[-1], flush=True)
    pd.DataFrame(summ).to_csv(ROOT/"results/generalisation_summary.csv", index=False)
    pd.concat(allrows).to_csv(ROOT/"results/generalisation_fronts.csv", index=False)
