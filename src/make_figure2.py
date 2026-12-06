from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
matplotlib.rcParams.update({"font.size": 9, "font.family": "serif"})

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.pipeline import Pipeline

DATA_PATH = str(ROOT / "data/training_dataset.csv")
INPUTS = ["LW_ratio", "D2", "n_fins"]
OUTPUTS = [("T_out_C", "$T_{out}$ (\u00b0C)"), ("eta_en", "$\\eta_{en}$"), ("IP", "IP (W)")]

df = pd.read_csv(DATA_PATH)
X = df[INPUTS].values
X_train, X_test, idx_train, idx_test = train_test_split(
    X, np.arange(len(X)), test_size=0.2, random_state=42)

fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), dpi=300)

for ax, (out, label) in zip(axes, OUTPUTS):
    y = df[out].values
    y_train, y_test = y[idx_train], y[idx_test]

    kernel = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(
        length_scale=[1.0, 1.0, 1.0], length_scale_bounds=(1e-2, 1e3), nu=2.5
    ) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e1))
    pipe = Pipeline([("scale", StandardScaler()),
                      ("reg", GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                                        n_restarts_optimizer=5, random_state=42))])
    pipe.fit(X_train, y_train)
    pred_train = pipe.predict(X_train)
    pred_test = pipe.predict(X_test)

    lims = [min(y.min(), pred_train.min(), pred_test.min()),
            max(y.max(), pred_train.max(), pred_test.max())]
    ax.plot(lims, lims, 'k-', linewidth=0.8, zorder=1)
    ax.scatter(y_train, pred_train, s=10, alpha=0.5, color='#1f5fa8', label='Train', zorder=2)
    ax.scatter(y_test, pred_test, s=14, alpha=0.8, color='#c0392b', marker='^', label='Test', zorder=3)
    ax.set_xlabel(f'Actual {label}')
    ax.set_ylabel(f'Predicted {label}')
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.grid(True, linewidth=0.3, alpha=0.4)

axes[0].legend(loc='upper left', fontsize=7, frameon=True)
plt.tight_layout()
plt.savefig(str(ROOT / "figures/fig2_surrogate_validation.png"), dpi=300, bbox_inches='tight')
print("saved fig2")
