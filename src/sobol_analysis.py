"""
Sobol global sensitivity analysis (GSA), computed from the original
(baseline-condition, 3-input) fitted Kriging surrogate -- the same
surrogate and design space used throughout Section III of the paper
(G=900 W/m^2, Tamb=25 C fixed; LW_ratio in [1,5], D2 in [0.02,0.2] m,
n_fins in [0,60]).

This upgrades the existing one-at-a-time partial-dependence sensitivity
sweep (sensitivity_analysis.py) to a variance-based global method that
also quantifies interaction effects between the three design variables,
via Sobol first-order (S1) and total-order (ST) indices. A large gap
between ST and S1 for a given variable indicates that variable
participates substantially in interactions with the other two, which
the one-at-a-time sweep cannot detect by construction.

Uses SALib's Saltelli sampling scheme; N=2048 base samples (so the total
number of surrogate evaluations is N*(2*d+2) = 2048*8 = 16384 for d=3
design variables -- cheap, since each evaluation only queries the
already-fitted Kriging surrogate, not the full correlation-based model).
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


import numpy as np
import pandas as pd
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol

from run_optimization import fit_final_surrogates, BOUNDS

PROBLEM = {
    "num_vars": 3,
    "names": ["LW_ratio", "D2", "n_fins"],
    "bounds": BOUNDS.tolist(),
}

N_BASE = 2048


def run_sobol(models=None, n_base=N_BASE, seed=42):
    if models is None:
        models = fit_final_surrogates()

    param_values = sobol_sample.sample(PROBLEM, n_base, calc_second_order=True, seed=seed)

    results = {}
    for out_name in ["eta_en", "IP"]:
        Y = models[out_name].predict(param_values)
        Si = sobol.analyze(PROBLEM, Y, calc_second_order=True, print_to_console=False, seed=seed)
        results[out_name] = Si

    rows = []
    for out_name, Si in results.items():
        for i, name in enumerate(PROBLEM["names"]):
            rows.append({
                "output": out_name, "variable": name,
                "S1": Si["S1"][i], "S1_conf": Si["S1_conf"][i],
                "ST": Si["ST"][i], "ST_conf": Si["ST_conf"][i],
            })
    df_main = pd.DataFrame(rows)

    # second-order (pairwise interaction) indices
    rows2 = []
    names = PROBLEM["names"]
    for out_name, Si in results.items():
        S2 = Si["S2"]
        for i in range(3):
            for j in range(i + 1, 3):
                rows2.append({
                    "output": out_name, "pair": f"{names[i]}-{names[j]}",
                    "S2": S2[i, j], "S2_conf": Si["S2_conf"][i, j],
                })
    df_interact = pd.DataFrame(rows2)

    return df_main, df_interact


if __name__ == "__main__":
    df_main, df_interact = run_sobol()
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda x: f"{x:8.4f}")
    print("--- First-order (S1) and total-order (ST) Sobol indices ---")
    print(df_main.to_string(index=False))
    print("\n--- Second-order (pairwise interaction) Sobol indices (S2) ---")
    print(df_interact.to_string(index=False))

    df_main.to_csv(str(ROOT / "results/sobol_main.csv"), index=False)
    df_interact.to_csv(str(ROOT / "results/sobol_interactions.csv"), index=False)
    print("\nSaved to results/sobol_main.csv and results/sobol_interactions.csv")
