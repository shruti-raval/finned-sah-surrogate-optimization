"""
Multi-condition robustness analysis: re-run NSGA-II at several fixed
operating conditions (G, Tamb_C) using the condition-augmented Kriging
surrogate (5 inputs: LW_ratio, D2, n_fins, G, Tamb_C), to show how the
Pareto front between thermal efficiency and improvement potential shifts
as the operating condition changes.

Design-variable search space and constraint are unchanged from the
single-condition optimization (same bounds, same 50-75 C outlet-temperature
band, same NSGA-II settings: pop=120, gen=150), so the only thing varying
between runs is which fixed (G, Tamb_C) pair is substituted into the
surrogate before the design-variable search.

Representative conditions chosen to span the sampled range (G: 500-1000
W/m^2, Tamb: 15-40 C):
    cool/overcast   : G=600,  Tamb=18 C
    baseline        : G=900,  Tamb=25 C   (matches the conference version,
                                           used as a consistency check)
    hot/clear       : G=1000, Tamb=35 C
    mild/variable   : G=750,  Tamb=30 C
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


import numpy as np
import pandas as pd
import joblib

from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling

MODELS_PATH = str(ROOT / "data/surrogate_conditions.joblib")
BOUNDS = np.array([[1.0, 5.0], [0.02, 0.2], [0.0, 60.0]])
T_OUT_LO, T_OUT_HI = 51.5, 75.0  # 50 C limit plus 1.5 C safety margin (5-input surrogate-to-solver tolerance)

CONDITIONS = {
    "cool_overcast":  {"G": 600.0,  "Tamb_C": 18.0},
    "baseline":       {"G": 900.0,  "Tamb_C": 25.0},
    "hot_clear":      {"G": 1000.0, "Tamb_C": 35.0},
    "mild_variable":  {"G": 750.0,  "Tamb_C": 30.0},
}


class SAHProblemCond(Problem):
    """Same 2-objective / 2-constraint formulation as the original SAHProblem,
    but the surrogate inputs are augmented with a FIXED (G, Tamb_C) pair,
    so only the 3 design variables are searched for each run."""
    def __init__(self, models, G, Tamb_C):
        super().__init__(n_var=3, n_obj=2, n_constr=2,
                          xl=BOUNDS[:, 0], xu=BOUNDS[:, 1])
        self.models = models
        self.G = G
        self.Tamb_C = Tamb_C

    def _evaluate(self, X, out, *args, **kwargs):
        n = X.shape[0]
        Xfull = np.column_stack([X, np.full(n, self.G), np.full(n, self.Tamb_C)])
        T_out = self.models["T_out_C"].predict(Xfull)
        eta_en = self.models["eta_en"].predict(Xfull)
        IP = self.models["IP"].predict(Xfull)

        f1 = -eta_en
        f2 = -IP
        g1 = T_OUT_LO - T_out
        g2 = T_out - T_OUT_HI

        out["F"] = np.column_stack([f1, f2])
        out["G"] = np.column_stack([g1, g2])


def run_condition(models, G, Tamb_C, pop_size=120, n_gen=150, seed=42):
    problem = SAHProblemCond(models, G, Tamb_C)
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(eta=20),
        eliminate_duplicates=True,
    )
    res = minimize(problem, algorithm, ("n_gen", n_gen), seed=seed, verbose=False)
    X = res.X
    F = res.F
    Xfull = np.column_stack([X, np.full(len(X), G), np.full(len(X), Tamb_C)])
    T_out_pred = models["T_out_C"].predict(Xfull)
    eta_en_pred = -F[:, 0]
    IP_pred = -F[:, 1]
    df = pd.DataFrame({
        "LW_ratio": X[:, 0], "D2": X[:, 1], "n_fins": np.round(X[:, 2]).astype(int),
        "G": G, "Tamb_C": Tamb_C,
        "T_out_C": T_out_pred, "eta_en": eta_en_pred, "IP": IP_pred,
    })
    return df.sort_values("eta_en").reset_index(drop=True)


def run_all_conditions():
    models = joblib.load(MODELS_PATH)
    all_fronts = {}
    for name, cond in CONDITIONS.items():
        df = run_condition(models, cond["G"], cond["Tamb_C"])
        all_fronts[name] = df
        print(f"{name:15s} G={cond['G']:.0f} Tamb={cond['Tamb_C']:.0f}C : "
              f"{len(df)} points, eta_en {df['eta_en'].min()*100:.1f}-{df['eta_en'].max()*100:.1f}%, "
              f"IP {df['IP'].min():.0f}-{df['IP'].max():.0f} W")
    combined = pd.concat(all_fronts.values(), keys=all_fronts.keys(), names=["condition"]).reset_index(level=0)
    out_path = str(ROOT / "results/pareto_fronts_by_condition.csv")
    combined.to_csv(out_path, index=False)
    print(f"\nSaved combined fronts to {out_path}")
    return all_fronts


if __name__ == "__main__":
    run_all_conditions()
