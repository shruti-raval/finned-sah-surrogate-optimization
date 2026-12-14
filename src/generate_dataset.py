"""
Generate the training dataset for the surrogate model.

Design variables (per Benhamza et al. 2021, Table 4, same ranges we inherit):
    L/W (aspect ratio): 1 - 5
    D2 (air duct height): 0.02 - 0.2 m
    n_fins: 0 - 60 (integer)

We use Latin Hypercube Sampling for better space-filling than the paper's
own 17-point Box-Behnken design, since we need enough points to train a
surrogate (ANN/Kriging) reliably, not just fit a low-order polynomial (RSM).
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


import numpy as np
import csv
from scipy.stats import qmc

from thermal_model import FixedProperties, DesignVariables, OperatingConditions
from solver import solve_sah
from performance import thermal_efficiency, exergy_metrics

N_SAMPLES = 150
SEED = 42

BOUNDS = {
    "LW_ratio": (1.0, 5.0),
    "D2": (0.02, 0.2),
    "n_fins": (0, 60),
}


def generate_lhs_samples(n=N_SAMPLES, seed=SEED):
    sampler = qmc.LatinHypercube(d=3, seed=seed)
    unit_samples = sampler.random(n=n)
    lw_lo, lw_hi = BOUNDS["LW_ratio"]
    d2_lo, d2_hi = BOUNDS["D2"]
    nf_lo, nf_hi = BOUNDS["n_fins"]

    lw = lw_lo + unit_samples[:, 0] * (lw_hi - lw_lo)
    d2 = d2_lo + unit_samples[:, 1] * (d2_hi - d2_lo)
    nf = np.round(nf_lo + unit_samples[:, 2] * (nf_hi - nf_lo)).astype(int)
    return lw, d2, nf


def run_dataset(n=N_SAMPLES, out_path=str(ROOT / "data/training_dataset.csv")):
    props = FixedProperties()
    oc = OperatingConditions(G=900.0, Tamb_C=25.0, theta_deg=30.0, Wv=5.0)

    lw_arr, d2_arr, nf_arr = generate_lhs_samples(n)

    rows = []
    n_failed = 0
    for i in range(n):
        dv = DesignVariables(LW_ratio=lw_arr[i], D2=d2_arr[i], n_fins=int(nf_arr[i]))
        try:
            r = solve_sah(props, dv, oc, N=50, max_outer=40, verbose=False)
            eta_en = thermal_efficiency(r["mdot"], props.C_air, r["T_out_K"],
                                         oc.Tamb_K, r["L"], r["W"], oc.G)
            ex = exergy_metrics(r["mdot"], props.C_air, r["T_out_K"], oc.Tamb_K,
                                 oc.Tamb_K, r["L"], r["W"], oc.G)

            # sanity guards: reject non-physical outputs (can occur at extreme
            # corners of the design space, e.g. D2 -> 0.02 with n_fins -> 60)
            if not (np.isfinite(r["T_out_C"]) and np.isfinite(eta_en)
                    and np.isfinite(ex["IP"]) and 0 < eta_en < 1
                    and r["T_out_C"] > oc.Tamb_C):
                n_failed += 1
                continue

            rows.append({
                "LW_ratio": dv.LW_ratio, "D2": dv.D2, "n_fins": dv.n_fins,
                "L": r["L"], "W": r["W"],
                "T_out_C": r["T_out_C"], "eta_en": eta_en,
                "IP": ex["IP"], "eta_ex": ex["eta_ex"], "SI": ex["SI"],
                "mdot": r["mdot"], "outer_iters": r["outer_iters"],
            })
        except Exception as e:
            n_failed += 1
            continue

        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{n} samples solved ({n_failed} failed so far)")

    print(f"\nDone: {len(rows)} valid samples, {n_failed} rejected/failed "
          f"out of {n} attempted.")

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved to {out_path}")
    return rows


if __name__ == "__main__":
    run_dataset()
