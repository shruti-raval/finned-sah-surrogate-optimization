Experimental-validation scripts (paper Section 3.1).
solver.py and thermal_model.py here are copies of ../ with three extra hooks used only for the rig comparison:
props.hf (fin height), props.W_override (collector width) and props.mdot_fixed (prescribed mass flow).
fit3.py fits (tau*alpha, kh, Cd) to the rig of Fakoor Pakdaman et al. (2011); fit_holdout.py is the hold-out test;
val_thermal.py is the thermal-only test with the measured flow; ryan_flow.py is the flow-exponent check against Ryan and Burek (2010).
Correlations from the rig paper are typed into the scripts; check them against the paper before reuse.
Run from this folder, e.g.  python3 fit3.py

Usage (from this folder, no other file needed; tested with a clean extract of the archive):
  python3 fit3.py            fit of (tau*alpha, kh, Cd) and rig comparison (Table 1)
  python3 fit_holdout.py     full fit, hold-out at 800 and 900 W/m2 and effective heat-transfer coefficient
  python3 ryan_flow.py       flow-exponent check against Ryan and Burek (2010)
  python3 val_thermal.py     thermal-only test with the measured flow
  python3 val_fakoor.py WV CD   comparison for a chosen wind speed and discharge coefficient
fak_h.py and fit_fakoor.py are earlier exploratory scripts that use the legacy factors kh = 0.674 and Cd = 0.703.
Calibration and hold-out use the same rig at different irradiances; the 60-degree case is not an independent test.
The copies of performance.py, solver.py and thermal_model.py differ from ../ intentionally (rig hooks, legacy defaults).
