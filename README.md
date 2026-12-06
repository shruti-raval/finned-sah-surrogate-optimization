# Surrogate-assisted multi-objective thermo-exergetic optimization of a finned solar air heater

Code and data for the paper "Surrogate-Assisted Multi-Objective Thermo-Exergetic Optimization of a Finned Solar Air Heater" (Raval, Damor, Pandya, Tadvi, Singh, Mazmudar; submitted to the International Journal of Applied Science and Engineering).

The repository contains a correlation-based thermal-exergy model of a finned natural-convection solar air heater, a Kriging (Gaussian process) surrogate, NSGA-II multi-objective optimization (thermal efficiency and exergetic improvement potential, IP), a five-input robustness surrogate, and Sobol global sensitivity analysis. The physical model follows Benhamza et al., Renewable Energy 169 (2021) 1190-1209, https://doi.org/10.1016/j.renene.2021.01.086, with three effective calibration factors (see `src/calib_params.json`).

## Requirements

Python 3.10 or later. Install the packages with

    pip install -r requirements.txt

## Layout

| Path | Content |
|---|---|
| `src/thermal_model.py`, `solver.py`, `performance.py` | Physical model, numerical solver, efficiency and exergy metrics |
| `src/calibrate.py`, `calib_params.json` | Calibration of the three effective factors and the resulting values |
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

The outlet-temperature lower bound used in the search is the 50 C limit plus a safety margin (0.5 C for the baseline front, 1.5 C for the four-condition fronts), set by `T_OUT_LO` in the two `run_optimization*.py` scripts, so that every design satisfies 50 C in the full model.

`verify_fronts.py` prints the numbers quoted in the paper: the full-model outlet temperatures, the surrogate errors, the comparison with the reference design (21.5 % higher IP at equal efficiency) and the condition-specific fronts. The paper's figures carry additional (a), (b), (c) panel labels added after generation.

## Notes on interpretation

IP in watts scales almost linearly with absorber area (length is fixed, so area is L^2 divided by the aspect ratio); the IP per unit area stays within 420-441 W/m2 across the front. The transmittance-absorptance product 0.552 is used only in the exergy balance. See the paper for details and limitations.

## Citation

Please cite the paper, and this repository through `CITATION.cff` (a DOI is minted when a release is archived on Zenodo).

## Licence

MIT, see `LICENSE`.
