from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
matplotlib.rcParams.update({"font.size": 9, "font.family": "serif"})

df = pd.read_csv(str(ROOT / "results/sobol_main.csv"))
vars_order = ["LW_ratio", "D2", "n_fins"]
var_labels = ["L/W", "$D_2$", "$n_f$"]

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), dpi=300, sharey=True)
for ax, out, title in zip(axes, ["eta_en", "IP"], [r"$\eta_{en}$", "IP"]):
    sub = df[df["output"] == out].set_index("variable").loc[vars_order]
    x = np.arange(len(vars_order))
    w = 0.35
    ax.bar(x - w/2, sub["S1"], width=w, label="$S_1$ (first-order)", color="#4C72B0")
    ax.bar(x + w/2, sub["ST"], width=w, label="$S_T$ (total-order)", color="#DD8452")
    ax.errorbar(x - w/2, sub["S1"], yerr=sub["S1_conf"], fmt="none", ecolor="k", elinewidth=0.6, capsize=2)
    ax.errorbar(x + w/2, sub["ST"], yerr=sub["ST_conf"], fmt="none", ecolor="k", elinewidth=0.6, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(var_labels)
    ax.set_title(title, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3, lw=0.4, axis="y")

axes[0].set_ylabel("Sobol index")
axes[0].legend(fontsize=6.5, loc="upper left")
fig.tight_layout()
fig.savefig(str(ROOT / "figures/Fig5_sobol_indices.png"))
print("Saved Fig5_sobol_indices.png")
