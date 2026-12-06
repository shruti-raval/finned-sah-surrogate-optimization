"""
Train and compare surrogate model candidates for the three outputs
(T_out, eta_en, IP) as functions of the three design variables
(LW_ratio, D2, n_fins).

Candidates:
  1. 2nd-order polynomial response surface (RSM) -- what the baseline paper
     itself used; included as a reference point, not because we expect it to
     win (small-to-medium novelty target: showing a modern surrogate beats
     the paper's own RSM is exactly the kind of small, defensible improvement
     the brief calls for).
  2. ANN (small MLP) -- flexible, standard choice for this data size/dim.
  3. Gaussian Process / Kriging -- often data-efficient for smooth physical
     responses with few (3) inputs; also what several papers in this space
     use (e.g. Kulkarni et al. 2015, screened earlier).

Selection is by 5-fold cross-validated R^2 and RMSE, per output, using a
held-out test set as the final independent check. We evaluate all three
outputs jointly (a candidate must generalize across T_out, eta_en, AND IP)
since the surrogate will drive optimization on all three simultaneously.
"""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error

DATA_PATH = str(ROOT / "data/training_dataset.csv")
OUTPUTS = ["T_out_C", "eta_en", "IP"]
INPUTS = ["LW_ratio", "D2", "n_fins"]


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df[INPUTS].values
    Y = {out: df[out].values for out in OUTPUTS}
    return X, Y, df


def build_candidates():
    """Return dict of name -> unfitted sklearn Pipeline."""
    candidates = {}

    # 1. RSM: 2nd-order polynomial + linear regression (matches the baseline
    #    paper's own methodology, Eq. 45 form)
    candidates["RSM (2nd-order poly)"] = Pipeline([
        ("scale", StandardScaler()),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("reg", LinearRegression()),
    ])

    # 2. ANN: small MLP, single hidden layer (data-appropriate for N~150,
    #    3 inputs -- a deep/wide net would overfit this dataset size)
    candidates["ANN (MLP)"] = Pipeline([
        ("scale", StandardScaler()),
        ("reg", MLPRegressor(hidden_layer_sizes=(16, 16), activation="tanh",
                              solver="lbfgs", max_iter=5000, alpha=1e-3,
                              random_state=42)),
    ])

    # 3. Kriging / Gaussian Process with a Matern kernel (smooth, physically
    #    motivated response surfaces; small WhiteKernel term for numerical
    #    stability / to absorb our solver's own iterative-convergence noise)
    kernel = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(
        length_scale=[1.0, 1.0, 1.0], length_scale_bounds=(1e-2, 1e3), nu=2.5
    ) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e1))
    candidates["Kriging (GP, Matern)"] = Pipeline([
        ("scale", StandardScaler()),
        ("reg", GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                          n_restarts_optimizer=5, random_state=42)),
    ])

    return candidates


def evaluate_candidates():
    X, Y, df = load_data()
    X_train, X_test, idx_train, idx_test = train_test_split(
        X, np.arange(len(X)), test_size=0.2, random_state=42)

    candidates = build_candidates()
    results = []

    for cand_name, pipeline_template in candidates.items():
        for out_name in OUTPUTS:
            y = Y[out_name]
            y_train, y_test = y[idx_train], y[idx_test]

            # 5-fold CV on the training set
            from sklearn.base import clone
            cv_scores_r2 = []
            cv_scores_rmse = []
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            for tr_idx, val_idx in kf.split(X_train):
                model = clone(pipeline_template)
                model.fit(X_train[tr_idx], y_train[tr_idx])
                pred = model.predict(X_train[val_idx])
                cv_scores_r2.append(r2_score(y_train[val_idx], pred))
                cv_scores_rmse.append(np.sqrt(mean_squared_error(y_train[val_idx], pred)))

            # final fit on full training set, evaluate on held-out test set
            model = clone(pipeline_template)
            model.fit(X_train, y_train)
            test_pred = model.predict(X_test)
            test_r2 = r2_score(y_test, test_pred)
            test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))

            results.append({
                "candidate": cand_name, "output": out_name,
                "cv_r2_mean": np.mean(cv_scores_r2), "cv_r2_std": np.std(cv_scores_r2),
                "cv_rmse_mean": np.mean(cv_scores_rmse),
                "test_r2": test_r2, "test_rmse": test_rmse,
            })

    return pd.DataFrame(results)


if __name__ == "__main__":
    res = evaluate_candidates()
    pd.set_option("display.width", 140)
    pd.set_option("display.float_format", lambda x: f"{x:8.4f}")
    print(res.to_string(index=False))

    print("\n--- Summary: mean test R^2 across all 3 outputs, per candidate ---")
    summary = res.groupby("candidate")[["test_r2", "test_rmse"]].mean()
    print(summary.sort_values("test_r2", ascending=False))
