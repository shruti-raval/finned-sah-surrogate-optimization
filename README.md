# Surrogate-assisted multi-objective thermo-exergetic optimization of a finned solar air heater

Code and data for the paper "Surrogate-Assisted Multi-Objective Thermo-Exergetic Optimization of a Finned Solar Air Heater" (Raval, Damor, Pandya, Tadvi, Singh, Mazmudar; submitted to the International Journal of Applied Science and Engineering).

The repository contains a correlation-based thermal-exergy model of a finned natural-convection solar air heater, a Kriging (Gaussian process) surrogate, NSGA-II multi-objective optimization (thermal efficiency and exergetic improvement potential, IP), a five-input robustness surrogate, and Sobol global sensitivity analysis. The physical model follows Benhamza et al., Renewable Energy 169 (2021) 1190-1209, https://doi.org/10.1016/j.renene.2021.01.086, with three effective factors that are anchored on measurements of a finned natural-convection rig (Fakoor Pakdaman et al., Energy Convers. Manage. 52 (2011) 1215-1225); see `src/calib_params.json` and `src/validation_rig/`. Version 1.1.0 replaces the calibration of v1.0.0, which was fitted to the numerical points of the baseline study and did not reproduce the measurements.

## Requirements

Python 3.10 or later. Install the packages with

    pip install -r requirements.txt

## Layout

| Path | Content |
|---|---|
| `src/thermal_model.py`, `solver.py`, `performance.py` | Physical model, numerical solver, efficiency and exergy metrics |
| `src/calib_params.json` | Effective factors (tau-alpha 0.612, convection multiplier 0.269, discharge coefficient 0.052); the legacy numerical calibration is kept in the file for reference |
| `src/calibrate.py` | Legacy calibration to the numerical points of the baseline study (v1.0.0) |
| `src/validation_rig/` | Fit and hold-out test against the measured rig (same rig, different irradiances), and the flow-exponent check; contains its own copies of `thermal_model.py`, `solver.py` and `performance.py` with extra hooks for the rig (fin height, collector width, prescribed mass flow); run the scripts from this folder or with their full path, they need no other file |
| `src/analysis_review*.py` | Equal-area, equal-sheet-metal, extended-bounds and calibration-robustness analyses |
| `src/generalisation_study.py` | NSGA-II on the full solver for inclination 30-60 deg and length 1.5-3 m |
| `src/validate_baseline.py`, `validate_table5.py` | Comparison of the model with the design points of the baseline study |
| `src/generate_dataset*.py` | Latin hypercube datasets (150 points, three inputs; 260 points, five inputs) |
| `src/train_surrogates*.py` | Kriging, polynomial RSM and neural-network comparison; five-input Kriging |
| `src/run_optimization*.py` | NSGA-II on the surrogates (baseline condition; four operating conditions) |
| `src/verify_fronts.py` | Re-evaluation of every front design in the full model, non-dominated filtering, comparison with the reference design, representative points |
| `src/sensitivity_analysis.py`, `sobol_analysis.py` | Partial-dependence sweeps and Sobol indices |
| `src/make_*.py` | Figures |
| `data/` | Training datasets |
| `results/` | Output tables |

## Reproducing the results

Run the scripts from the repository root in this order. All random seeds are fixed, and the full sequence takes a few minutes on a laptop.

    cd src
    python generate_dataset.py
    python generate_dataset_conditions.py
    python train_surrogates.py
    python train_surrogate_conditions.py
    python run_optimization.py
    python run_optimization_conditions.py
    python verify_fronts.py
    python sensitivity_analysis.py
    python sobol_analysis.py
    python make_paper_figures.py
    python make_figure2.py
    python make_figure3.py
    python make_figure5_sobol.py
    python make_graphical_abstract.py

The outlet-temperature lower bound used in the search is the 50 C limit plus a safety margin (0.5 C for the baseline front, 1.5 C for the four-condition fronts), set by `T_OUT_LO` in the two `run_optimization*.py` scripts; the upper bound of 75 C has no margin. The search uses the surrogates, so some candidates fall outside 50-75 C in the full model (2 of 120 for the baseline front; 17 of 480 for the four condition fronts, 15 of them at the hot, clear condition). `verify_fronts.py` therefore re-evaluates every candidate in the full model, removes the candidates whose full-precision outlet temperature lies outside 50-75 C, and only then determines the non-dominated set (both objectives are maximized). This post-hoc filtering is not equivalent to a constrained re-run of NSGA-II. The unfiltered non-dominated sets are kept in `results/*_nd_unfiltered.csv` and the full candidate lists in `results/pareto_front_solver.csv` and `results/pareto_fronts_by_condition_solver.csv`.

`verify_fronts.py` prints the numbers quoted in the paper: the full-model outlet temperatures, the surrogate errors, the comparison with the reference design (by interpolation the front reaches 30.7 % more IP at the same efficiency, but this is mostly a larger absorber; see the equal-area and equal-sheet-metal analyses in `analysis_review*.py`) and the condition-specific fronts. The 21.5 % figure of version 1.0.0 belonged to the earlier calibration and is no longer used. The paper's figures carry additional (a), (b), (c) panel labels added after generation.

## Notes on interpretation

IP in watts scales almost linearly with absorber area (the collector length is fixed at 2 m, so the area is L^2 divided by the aspect ratio); the IP per unit area stays within 477-515 W/m2 across the front. At equal absorber area the best design raises efficiency by about 13.6 points and changes IP by -2% to +3%. The sheet-metal area (absorber plus fin plan area, nf x D2 x L) is only a material proxy; designs at equal sheet-metal area are not claimed to have equal mass, cost or other constraints. The flow coefficient is specific to the calibration rig and must be re-fitted for another collector. The fin-channel friction share is a post-processing indicator (`analysis_review.py`, `friction_share`); it is not coupled into the flow solution. The rank-order stability under alternative calibrations (`results/robustness_calibration.csv`) refers to the same front designs re-evaluated; under three of the five calibrations the outlet temperatures fall outside 50-75 C, and the equal-material result was evaluated for the anchored calibration only. See the paper for details and limitations.

## Citation

Please cite the paper, and this repository through `CITATION.cff` (a DOI is minted when a release is archived on Zenodo).

## Licence

MIT, see `LICENSE`.
