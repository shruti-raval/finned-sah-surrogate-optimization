"""
NSGA-II multi-objective optimization on the fitted Kriging surrogate.

Objectives (following the baseline paper's own framing, Table 10):
    maximize eta_en   (thermal efficiency)
    maximize IP        (improvement potential)
Constraint:
    50 C <= T_out <= 75 C   (food-drying suitable range, per Benhamza et al.)

Design variables: LW_ratio in [1,5], D2 in [0.02,0.2] m, n_fins in [0,60]
(n_fins treated as continuous during the GA search, then rounded for the
final reported Pareto set, consistent with how such integer-relaxation is
standard practice in continuous multi-objective GAs).
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.pipeline import Pipeline

from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling

DATA_PATH = str(ROOT / "data/training_dataset.csv")
INPUTS = ["LW_ratio", "D2", "n_fins"]
OUTPUTS = ["T_out_C", "eta_en", "IP"]

BOUNDS = np.array([[1.0, 5.0], [0.02, 0.2], [0.0, 60.0]])
T_OUT_LO, T_OUT_HI = 50.5, 75.0  # 50 C limit plus 0.5 C safety margin (surrogate-to-solver tolerance)


def fit_final_surrogates():
    df = pd.read_csv(DATA_PATH)
    X = df[INPUTS].values
    models = {}
    for out in OUTPUTS:
        y = df[out].values
        kernel = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(
            length_scale=[1.0, 1.0, 1.0], length_scale_bounds=(1e-2, 1e3), nu=2.5
        ) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e1))
        pipe = Pipeline([
            ("scale", StandardScaler()),
            ("reg", GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                              n_restarts_optimizer=5, random_state=42)),
        ])
        pipe.fit(X, y)
        models[out] = pipe
    return models


class SAHProblem(Problem):
    """
    2 objectives (both converted to minimization, pymoo convention):
        f1 = -eta_en   (maximize eta_en)
        f2 = -IP       (maximize IP)
    1 inequality constraint pair for the T_out band, expressed as 2 constraints:
        g1 = T_OUT_LO - T_out <= 0
        g2 = T_out - T_OUT_HI <= 0
    """
    def __init__(self, models):
        super().__init__(n_var=3, n_obj=2, n_constr=2,
                          xl=BOUNDS[:, 0], xu=BOUNDS[:, 1])
        self.models = models

    def _evaluate(self, X, out, *args, **kwargs):
        T_out = self.models["T_out_C"].predict(X)
        eta_en = self.models["eta_en"].predict(X)
        IP = self.models["IP"].predict(X)

        f1 = -eta_en
        f2 = -IP
        g1 = T_OUT_LO - T_out
        g2 = T_out - T_OUT_HI

        out["F"] = np.column_stack([f1, f2])
        out["G"] = np.column_stack([g1, g2])


def run_nsga2(pop_size=120, n_gen=150, seed=42):
    models = fit_final_surrogates()
    problem = SAHProblem(models)

    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(eta=20),
        eliminate_duplicates=True,
    )

    res = minimize(problem, algorithm, ("n_gen", n_gen), seed=seed, verbose=False)

    X = res.X
    F = res.F  # [-eta_en, -IP]

    T_out_pred = models["T_out_C"].predict(X)
    eta_en_pred = -F[:, 0]
    IP_pred = -F[:, 1]

    df_pareto = pd.DataFrame({
        "LW_ratio": X[:, 0], "D2": X[:, 1], "n_fins": np.round(X[:, 2]).astype(int),
        "T_out_C": T_out_pred, "eta_en": eta_en_pred, "IP": IP_pred,
    })
    df_pareto = df_pareto.sort_values("eta_en").reset_index(drop=True)
    return df_pareto, res


if __name__ == "__main__":
    df_pareto, res = run_nsga2()
    print(f"Pareto front: {len(df_pareto)} non-dominated solutions found")
    print(f"\neta_en range: {df_pareto['eta_en'].min()*100:.2f}% - {df_pareto['eta_en'].max()*100:.2f}%")
    print(f"IP range: {df_pareto['IP'].min():.1f} - {df_pareto['IP'].max():.1f} W")
    print(f"T_out range: {df_pareto['T_out_C'].min():.2f} - {df_pareto['T_out_C'].max():.2f} C "
          f"(constraint: [{T_OUT_LO},{T_OUT_HI}])")

    out_path = str(ROOT / "results/pareto_front.csv")
    df_pareto.to_csv(out_path, index=False)
    print(f"\nSaved to {out_path}")

    print("\n--- Representative points (min eta, max eta, max IP) ---")
    print(df_pareto.iloc[[0, -1, df_pareto['IP'].idxmax()]].to_string(index=False))
