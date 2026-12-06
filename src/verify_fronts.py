"""Re-evaluate the surrogate-based Pareto fronts with the full physical model.

For every design on the three-input front and on the four condition-specific
five-input fronts, the fin count is rounded to an integer, the design is solved
with the full thermal-exergy model, and the non-dominated set is re-determined
from the full-model efficiency and IP. Also compares the front with the
reference design, reports the outlet-temperature feasibility, and writes the
eight representative design points.

Run after run_optimization.py and run_optimization_conditions.py.
"""
from pathlib import Path
import numpy as np, pandas as pd
from thermal_model import FixedProperties, DesignVariables, OperatingConditions
from solver import solve_sah
from performance import thermal_efficiency, exergy_metrics

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PROPS = FixedProperties()
REF = (1.28, 0.067, 49)          # reference design: aspect ratio, duct height (m), fins


def evaluate(lw, d2, nf, G=900.0, Ta=25.0):
    oc = OperatingConditions(G=G, Tamb_C=Ta)
    r = solve_sah(PROPS, DesignVariables(lw, d2, int(round(nf))), oc)
    eta = thermal_efficiency(r["mdot"], PROPS.C_air, r["T_out_K"], oc.Tamb_K, r["L"], r["W"], oc.G)
    ex = exergy_metrics(r["mdot"], PROPS.C_air, r["T_out_K"], oc.Tamb_K, oc.Tamb_K, r["L"], r["W"], oc.G)
    return r["T_out_C"], 100 * eta, ex["IP"], r["L"] * r["W"]


def non_dominated(df):
    e, ip = df.eta.values, df.IP.values
    keep = [i for i in range(len(df))
            if not any((e[j] >= e[i]) and (ip[j] >= ip[i]) and (e[j] > e[i] or ip[j] > ip[i])
                       for j in range(len(df)) if j != i)]
    return df.iloc[keep].sort_values("eta").reset_index(drop=True)


def reevaluate(front, G=None, Ta=None):
    rows = []
    for _, x in front.iterrows():
        g = x.G if G is None else G
        t = x.Tamb_C if Ta is None else Ta
        rows.append(evaluate(x.LW_ratio, x.D2, x.n_fins, g, t))
    out = pd.DataFrame(rows, columns=["Tout", "eta", "IP", "area"])
    return pd.concat([front[["LW_ratio", "D2", "n_fins"]].reset_index(drop=True), out], axis=1)


def main():
    # ---- three-input (baseline-condition) front
    pf = pd.read_csv(RES / "pareto_front.csv")
    full = reevaluate(pf, G=900.0, Ta=25.0)
    full.to_csv(RES / "pareto_front_solver.csv", index=False)
    nd = non_dominated(full)
    nd.to_csv(RES / "pareto_front_solver_nd.csv", index=False)
    d_t = np.abs(full.Tout - pf.T_out_C)
    d_e = np.abs(full.eta - 100 * pf.eta_en)
    d_i = 100 * np.abs(full.IP - pf.IP) / pf.IP
    print(f"three-input front: {len(pf)} designs, {len(nd)} non-dominated after re-evaluation")
    print(f"  full-model outlet temperature {full.Tout.min():.2f}-{full.Tout.max():.2f} C, below 50 C: {(full.Tout < 50).sum()}")
    print(f"  max surrogate error: Tout {d_t.max():.2f} C, eta {d_e.max():.2f} points, IP {d_i.max():.2f} %")
    print(f"  IP per area {(nd.IP / nd.area).min():.0f}-{(nd.IP / nd.area).max():.0f} W/m2")

    # ---- reference design versus the front
    t, e, ip, a = evaluate(*REF)
    ip_at = np.interp(e, nd.eta, nd.IP)
    eta_at = np.interp(-ip, -nd.IP.values, nd.eta.values)
    print(f"reference: Tout {t:.2f} C, eta {e:.2f} %, IP {ip:.1f} W, area {a:.2f} m2")
    print(f"  front IP at same efficiency {ip_at:.0f} W ({100 * (ip_at / ip - 1):.1f} %)")
    print(f"  front efficiency at same IP {eta_at:.2f} % (+{eta_at - e:.2f} points)")
    print(f"  designs exceeding the reference in both objectives: {((nd.eta >= e) & (nd.IP >= ip)).sum()}")

    # ---- eight representative points (evenly spaced along the surrogate front)
    f = pf.sort_values("eta_en").reset_index(drop=True)
    idx = np.linspace(0, len(f) - 1, 8).astype(int)
    rep = reevaluate(f.iloc[idx].reset_index(drop=True), G=900.0, Ta=25.0)
    rep.index = [f"P{i + 1}" for i in range(8)]
    rep.to_csv(RES / "representative_points.csv")
    print(rep.round(3).to_string())

    # ---- four-condition fronts
    c = pd.read_csv(RES / "pareto_fronts_by_condition.csv")
    full_c, nd_c = [], []
    for name, g in c.groupby("condition"):
        g = g.reset_index(drop=True)
        r = reevaluate(g)
        r.insert(0, "condition", name)
        r["G"], r["Tamb_C"] = g.G, g.Tamb_C
        n = non_dominated(r)
        d_e = np.abs(r.eta - 100 * g.eta_en)
        d_i = 100 * np.abs(r.IP - g.IP) / g.IP
        d_t = np.abs(r.Tout - g.T_out_C)
        print(f"{name}: {len(r)} designs, {len(n)} non-dominated, min Tout {r.Tout.min():.2f} C, "
              f"max error: eta {d_e.max():.2f} points, IP {d_i.max():.2f} %, Tout {d_t.max():.2f} C; "
              f"eta {n.eta.min():.1f}-{n.eta.max():.1f} %, IP {n.IP.min():.0f}-{n.IP.max():.0f} W")
        full_c.append(r); nd_c.append(n)
    pd.concat(full_c).to_csv(RES / "pareto_fronts_by_condition_solver.csv", index=False)
    pd.concat(nd_c).to_csv(RES / "pareto_fronts_by_condition_solver_nd.csv", index=False)


if __name__ == "__main__":
    main()
