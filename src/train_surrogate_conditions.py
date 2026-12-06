"""
Train the condition-augmented Kriging surrogate for the multi-condition
robustness analysis: inputs are (LW_ratio, D2, n_fins, G, Tamb_C) instead of
just the three design variables, so the fitted surrogate can be queried at
any operating condition within the sampled range.

Same evaluation protocol as the original (conference) surrogate comparison:
80/20 train-test split, 5-fold CV on the training set, held-out test R^2/RMSE,
evaluated jointly across all three outputs (T_out, eta_en, IP). Kriging
(Matern kernel) is used directly here since it was already selected, on the
same methodology, as the best of three candidates in the original analysis;
re-litigating that three-way comparison is not repeated for this extension.
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import r2_score, mean_squared_error
import joblib

DATA_PATH = str(ROOT / "data/training_dataset_conditions.csv")
OUTPUTS = ["T_out_C", "eta_en", "IP"]
INPUTS = ["LW_ratio", "D2", "n_fins", "G", "Tamb_C"]


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df[INPUTS].values
    Y = {out: df[out].values for out in OUTPUTS}
    return X, Y, df


def build_kriging():
    kernel = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(
        length_scale=[1.0] * len(INPUTS), length_scale_bounds=(1e-2, 1e3), nu=2.5
    ) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e1))
    return Pipeline([
        ("scale", StandardScaler()),
        ("reg", GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                          n_restarts_optimizer=5, random_state=42)),
    ])


def evaluate_and_fit():
    X, Y, df = load_data()
    X_train, X_test, idx_train, idx_test = train_test_split(
        X, np.arange(len(X)), test_size=0.2, random_state=42)

    results = []
    fitted = {}
    for out_name in OUTPUTS:
        y = Y[out_name]
        y_train, y_test = y[idx_train], y[idx_test]

        cv_r2, cv_rmse = [], []
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        for tr_idx, val_idx in kf.split(X_train):
            model = clone(build_kriging())
            model.fit(X_train[tr_idx], y_train[tr_idx])
            pred = model.predict(X_train[val_idx])
            cv_r2.append(r2_score(y_train[val_idx], pred))
            cv_rmse.append(np.sqrt(mean_squared_error(y_train[val_idx], pred)))

        model = clone(build_kriging())
        model.fit(X_train, y_train)
        test_pred = model.predict(X_test)
        test_r2 = r2_score(y_test, test_pred)
        test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))

        results.append({
            "output": out_name,
            "cv_r2_mean": np.mean(cv_r2), "cv_r2_std": np.std(cv_r2),
            "test_r2": test_r2, "test_rmse": test_rmse,
        })
        fitted[out_name] = model

    # refit on ALL data for downstream use (robustness-sweep NSGA-II + Sobol)
    final_models = {}
    for out_name in OUTPUTS:
        m = clone(build_kriging())
        m.fit(X, Y[out_name])
        final_models[out_name] = m

    joblib.dump(final_models, str(ROOT / "data/surrogate_conditions.joblib"))
    return pd.DataFrame(results), final_models


if __name__ == "__main__":
    res, models = evaluate_and_fit()
    pd.set_option("display.float_format", lambda x: f"{x:8.4f}")
    print(res.to_string(index=False))
    print("\nSaved fitted condition-augmented surrogate to surrogate_conditions.joblib")
