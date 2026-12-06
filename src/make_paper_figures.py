"""Pareto-front figures (efficiency versus IP) from the full-model re-evaluation.
Run after verify_fronts.py. Writes figures/pareto_front.png and figures/pareto_conditions.png."""
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
matplotlib.rcParams.update({"font.size": 10, "font.family": "serif", "axes.linewidth": 0.8})

df = pd.read_csv(RES / "pareto_front_solver_nd.csv").sort_values("eta")
fig, ax = plt.subplots(figsize=(4.6, 3.4), dpi=300)
ax.plot(df.eta, df.IP, "-o", color="#1f5fa8", ms=3, lw=1.2, label="Pareto front")
ax.plot(50.92, 1357.3, "*", color="#c0392b", ms=13, mec="black", mew=0.5,
        label="Reference design (dominated)", zorder=5)
ax.set_xlabel("Thermal efficiency (%)"); ax.set_ylabel("Improvement potential, IP (W)")
ax.set_xlim(35, 75); ax.set_ylim(0, 2200); ax.grid(True, lw=0.4, alpha=0.5)
ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
plt.tight_layout(); plt.savefig(FIG / "pareto_front.png", dpi=300, bbox_inches="tight")

d = pd.read_csv(RES / "pareto_fronts_by_condition_solver_nd.csv")
LAB = {"cool_overcast": "G=600 W/m², Tamb=18 °C", "mild_variable": "G=750 W/m², Tamb=30 °C",
       "baseline": "G=900 W/m², Tamb=25 °C (baseline)", "hot_clear": "G=1000 W/m², Tamb=35 °C"}
MK = {"cool_overcast": "o", "mild_variable": "s", "baseline": "^", "hot_clear": "D"}
fig, ax = plt.subplots(figsize=(3.4, 2.6), dpi=300)
for c in LAB:
    g = d[d.condition == c].sort_values("eta")
    ax.plot(g.eta, g.IP, marker=MK[c], ms=2.5, lw=1.0, label=LAB[c])
ax.set_xlabel("Thermal efficiency (%)"); ax.set_ylabel("Improvement potential, IP (W)")
ax.set_ylim(top=3000); ax.legend(fontsize=5.5, loc="upper center", framealpha=0.9); ax.grid(alpha=0.3, lw=0.4)
fig.tight_layout(); fig.savefig(FIG / "pareto_conditions.png")
