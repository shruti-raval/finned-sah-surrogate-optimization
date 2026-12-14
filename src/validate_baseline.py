"""
Validate the rebuilt model against Benhamza et al. (2021), Table 11
"baseline design" (not optimized):
    L/W = 2, D2 = 0.03 m, n_fins = 24, G = 900 W/m^2, Tamb = 25 C
    Reported: T_out = 61.16 C, eta_en = 44.73 %, IP = 1171 W
"""

from thermal_model import FixedProperties, DesignVariables, OperatingConditions
from solver import solve_sah
from performance import thermal_efficiency, exergy_metrics

props = FixedProperties()
oc = OperatingConditions(G=900.0, Tamb_C=25.0, theta_deg=30.0, Wv=5.0)
dv = DesignVariables(LW_ratio=2.0, D2=0.03, n_fins=24)

result = solve_sah(props, dv, oc, N=60, verbose=True)

print("\n--- Geometry ---")
print(f"L = {result['L']:.4f} m, W = {result['W']:.4f} m")

print("\n--- Solved state ---")
print(f"mdot = {result['mdot']:.5f} kg/s")
print(f"T_out = {result['T_out_C']:.2f} C   (paper reports 61.16 C)")

eta_en = thermal_efficiency(result["mdot"], props.C_air, result["T_out_K"],
                             oc.Tamb_K, result["L"], result["W"], oc.G)
print(f"eta_en = {eta_en*100:.2f} %   (paper reports 44.73 %)")

ex = exergy_metrics(result["mdot"], props.C_air, result["T_out_K"], oc.Tamb_K,
                     oc.Tamb_K, result["L"], result["W"], oc.G,
                     )
print(f"IP = {ex['IP']:.2f} W   (paper reports 1171 W)")
print(f"eta_ex = {ex['eta_ex']*100:.3f} %")
print(f"SI = {ex['SI']:.4f}")
