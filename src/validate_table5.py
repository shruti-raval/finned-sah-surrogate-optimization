from thermal_model import FixedProperties, DesignVariables, OperatingConditions
from solver import solve_sah
from performance import thermal_efficiency, exergy_metrics

props = FixedProperties()
oc = OperatingConditions(G=900.0, Tamb_C=25.0, theta_deg=30.0, Wv=5.0)

# A few rows from Table 5 (design point, L/W, D2, nf, reported Tout, eta_en, IP)
cases = [
    ("center (pt 2/6/13/14/17)", 3, 0.11, 30, 43.90, 62.18, 569.49),
    ("pt 1", 1, 0.11, 60, 42.98, 57.84, 1716.98),
    ("pt 3", 5, 0.11, 60, 48.52, 66.18, 936.26),
    ("pt 15", 1, 0.02, 30, 65.25, 33.46, 1701.36),
]

print(f"{'case':30s} {'Tout_sim':>10s} {'Tout_paper':>10s} {'err%':>7s}  "
      f"{'eta_sim':>9s} {'eta_paper':>10s} {'err%':>7s}  "
      f"{'IP_sim':>9s} {'IP_paper':>9s} {'err%':>7s}")

for name, lw, d2, nf, Tout_p, eta_p, IP_p in cases:
    dv = DesignVariables(LW_ratio=lw, D2=d2, n_fins=nf)
    r = solve_sah(props, dv, oc, N=60, verbose=False)
    eta = thermal_efficiency(r["mdot"], props.C_air, r["T_out_K"], oc.Tamb_K,
                              r["L"], r["W"], oc.G)
    ex = exergy_metrics(r["mdot"], props.C_air, r["T_out_K"], oc.Tamb_K, oc.Tamb_K,
                         r["L"], r["W"], oc.G, )

    Tout_err = 100 * (r["T_out_C"] - Tout_p) / Tout_p
    eta_err = 100 * (eta * 100 - eta_p) / eta_p
    IP_err = 100 * (ex["IP"] - IP_p) / IP_p

    print(f"{name:30s} {r['T_out_C']:10.2f} {Tout_p:10.2f} {Tout_err:7.1f}  "
          f"{eta*100:9.2f} {eta_p:10.2f} {eta_err:7.1f}  "
          f"{ex['IP']:9.1f} {IP_p:9.1f} {IP_err:7.1f}")
