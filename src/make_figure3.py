from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
matplotlib.rcParams.update({"font.size": 9, "font.family": "serif"})

from run_optimization import fit_final_surrogates

models = fit_final_surrogates()
df = pd.read_csv(str(ROOT / "data/training_dataset.csv"))
nf_mean = df['n_fins'].mean()

lw = np.linspace(1, 5, 60)
d2 = np.linspace(0.02, 0.2, 60)
LW, D2 = np.meshgrid(lw, d2)
X_grid = np.column_stack([LW.ravel(), D2.ravel(), np.full(LW.size, nf_mean)])

IP_grid = models['IP'].predict(X_grid).reshape(LW.shape)
eta_grid = models['eta_en'].predict(X_grid).reshape(LW.shape) * 100

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7), dpi=300)

c1 = axes[0].contourf(LW, D2, IP_grid, levels=20, cmap='viridis')
axes[0].set_xlabel('Aspect ratio, L/W')
axes[0].set_ylabel('Duct height, $D_2$ (m)')
axes[0].set_title('Improvement potential, IP (W)', fontsize=9)
cb1 = fig.colorbar(c1, ax=axes[0]); cb1.ax.tick_params(labelsize=7)

c2 = axes[1].contourf(LW, D2, eta_grid, levels=20, cmap='plasma')
axes[1].set_xlabel('Aspect ratio, L/W')
axes[1].set_ylabel('Duct height, $D_2$ (m)')
axes[1].set_title('Thermal efficiency, $\\eta_{en}$ (%)', fontsize=9)
cb2 = fig.colorbar(c2, ax=axes[1]); cb2.ax.tick_params(labelsize=7)

plt.tight_layout()
plt.savefig(str(ROOT / "figures/fig3_response_surfaces.png"), dpi=300, bbox_inches='tight')
print("saved fig3")
