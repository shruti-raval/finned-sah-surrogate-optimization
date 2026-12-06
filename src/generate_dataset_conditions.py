"""
Extended-input dataset generator for the multi-condition robustness analysis
(journal-paper extension of the ICAMDES-26 conference version).

Adds solar irradiance (G) and ambient temperature (Tamb) as two further
sampled inputs alongside the three original design variables (LW_ratio, D2,
n_fins), so that a single surrogate can be queried at any operating
condition within the sampled range, not just the single fixed condition
(G=900 W/m^2, Tamb=25 C) used in the conference version.

Tilt angle (theta_deg=30) and wind speed (Wv=5 m/s) are held fixed at the
baseline paper's values -- varying them too is left for future work and is
stated as a scope limitation, consistent with the rest of this paper's
disclosed-assumption style.

Ranges:
    G    : 500 - 1000 W/m^2  (representative daytime solar-irradiance range
                              for food-drying operation, excluding early
                              morning/late evening/heavily overcast extremes)
    Tamb : 15 - 40 C          (representative year-round daytime ambient
                              range for the application context)
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


import numpy as np
import csv
from scipy.stats import qmc

from thermal_model import FixedProperties, DesignVariables, OperatingConditions
from solver import solve_sah
from performance import thermal_efficiency, exergy_metrics

N_SAMPLES = 260
SEED = 7

BOUNDS = {
    "LW_ratio": (1.0, 5.0),
    "D2": (0.02, 0.2),
    "n_fins": (0, 60),
    "G": (500.0, 1000.0),
    "Tamb_C": (15.0, 40.0),
}


def generate_lhs_samples(n=N_SAMPLES, seed=SEED):
    sampler = qmc.LatinHypercube(d=5, seed=seed)
    u = sampler.random(n=n)
    lw_lo, lw_hi = BOUNDS["LW_ratio"]
    d2_lo, d2_hi = BOUNDS["D2"]
    nf_lo, nf_hi = BOUNDS["n_fins"]
    g_lo, g_hi = BOUNDS["G"]
    ta_lo, ta_hi = BOUNDS["Tamb_C"]

    lw = lw_lo + u[:, 0] * (lw_hi - lw_lo)
    d2 = d2_lo + u[:, 1] * (d2_hi - d2_lo)
    nf = np.round(nf_lo + u[:, 2] * (nf_hi - nf_lo)).astype(int)
    g = g_lo + u[:, 3] * (g_hi - g_lo)
    ta = ta_lo + u[:, 4] * (ta_hi - ta_lo)
    return lw, d2, nf, g, ta


def run_dataset(n=N_SAMPLES, out_path=str(ROOT / "data/training_dataset_conditions.csv")):
    props = FixedProperties()
    lw_arr, d2_arr, nf_arr, g_arr, ta_arr = generate_lhs_samples(n)

    rows = []
    n_failed = 0
    for i in range(n):
        dv = DesignVariables(LW_ratio=lw_arr[i], D2=d2_arr[i], n_fins=int(nf_arr[i]))
        oc = OperatingConditions(G=float(g_arr[i]), Tamb_C=float(ta_arr[i]),
                                  theta_deg=30.0, Wv=5.0)
        try:
            r = solve_sah(props, dv, oc, N=50, max_outer=40, verbose=False)
            eta_en = thermal_efficiency(r["mdot"], props.C_air, r["T_out_K"],
                                         oc.Tamb_K, r["L"], r["W"], oc.G)
            ex = exergy_metrics(r["mdot"], props.C_air, r["T_out_K"], oc.Tamb_K,
                                 oc.Tamb_K, r["L"], r["W"], oc.G)

            if not (np.isfinite(r["T_out_C"]) and np.isfinite(eta_en)
                    and np.isfinite(ex["IP"]) and 0 < eta_en < 1
                    and r["T_out_C"] > oc.Tamb_C):
                n_failed += 1
                continue

            rows.append({
                "LW_ratio": dv.LW_ratio, "D2": dv.D2, "n_fins": dv.n_fins,
                "G": oc.G, "Tamb_C": oc.Tamb_C,
                "L": r["L"], "W": r["W"],
                "T_out_C": r["T_out_C"], "eta_en": eta_en,
                "IP": ex["IP"], "eta_ex": ex["eta_ex"], "SI": ex["SI"],
                "mdot": r["mdot"], "outer_iters": r["outer_iters"],
            })
        except Exception:
            n_failed += 1
            continue

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{n} samples solved ({n_failed} failed so far)")

    print(f"\nDone: {len(rows)} valid samples, {n_failed} rejected/failed out of {n} attempted.")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved to {out_path}")
    return rows


if __name__ == "__main__":
    run_dataset()
