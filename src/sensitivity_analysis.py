"""
Partial-dependence sensitivity analysis using the fitted Kriging surrogate.

For each design variable, sweep it across its full range while holding the
other two fixed at the dataset's mean values, and record the surrogate's
predicted eta_en and IP. This mirrors the style of Benhamza et al.'s own
Figs. 11-17 (which sliced their RSM equations one variable at a time), but
here the slices come from our validated Kriging surrogate instead of a
2nd-order polynomial -- giving a same-style, directly comparable analysis
that also serves as a secondary sanity check on the surrogate's behavior
(smooth, physically plausible trends are expected; sharp discontinuities
would flag a problem).
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


import numpy as np
import pandas as pd
from train_surrogates import load_data
from run_optimization import fit_final_surrogates, INPUTS

N_SWEEP = 40


def run_sensitivity():
    X, Y, df = load_data()
    models = fit_final_surrogates()

    means = {inp: df[inp].mean() for inp in INPUTS}
    bounds = {
        "LW_ratio": (1.0, 5.0),
        "D2": (0.02, 0.2),
        "n_fins": (0.0, 60.0),
    }

    results = {}
    for sweep_var in INPUTS:
        lo, hi = bounds[sweep_var]
        sweep_vals = np.linspace(lo, hi, N_SWEEP)

        X_sweep = np.tile([means["LW_ratio"], means["D2"], means["n_fins"]], (N_SWEEP, 1))
        col_idx = INPUTS.index(sweep_var)
        X_sweep[:, col_idx] = sweep_vals

        eta_pred = models["eta_en"].predict(X_sweep)
        IP_pred = models["IP"].predict(X_sweep)
        Tout_pred = models["T_out_C"].predict(X_sweep)

        results[sweep_var] = pd.DataFrame({
            sweep_var: sweep_vals, "eta_en": eta_pred, "IP": IP_pred, "T_out_C": Tout_pred,
        })

    # simple sensitivity magnitude: range of predicted output over the sweep,
    # normalized by the output's overall dataset range (comparable across vars)
    eta_range_full = df["eta_en"].max() - df["eta_en"].min()
    IP_range_full = df["IP"].max() - df["IP"].min()

    print(f"{'variable':10s} {'eta_en swing':>14s} {'eta_en swing %':>16s} "
          f"{'IP swing':>10s} {'IP swing %':>12s}")
    for var, d in results.items():
        eta_swing = d["eta_en"].max() - d["eta_en"].min()
        IP_swing = d["IP"].max() - d["IP"].min()
        print(f"{var:10s} {eta_swing*100:14.2f} {100*eta_swing/eta_range_full:16.1f} "
              f"{IP_swing:10.1f} {100*IP_swing/IP_range_full:12.1f}")

    return results, means


if __name__ == "__main__":
    results, means = run_sensitivity()
    print(f"\n(sweeps hold the other two variables at dataset means: {means})")

    for var, d in results.items():
        out_path = str(ROOT / f"results/sensitivity_{var}.csv")
        d.to_csv(out_path, index=False)
