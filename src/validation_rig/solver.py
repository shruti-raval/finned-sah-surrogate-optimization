"""
Steady-state solver for the finned SAH thermal model (Benhamza et al. 2021).

Strategy
--------
The design-optimization study in the paper is run under STEADY STATE
(their Sec. 2.5: "all the numerical experiments ... were carried out under:
(1) steady state; (2) fixed solar radiation G = 900 W/m^2, (3) Tamb = 25 C").
We therefore solve the steady-state (dT/dt = 0) reduction of Eqs. (3)-(7),
discretized along the flow direction x, coupled to the natural-convection
mass-flow correlation (Eq. 19), which itself depends on the mean fluid
temperature -> outer fixed-point iteration on mdot.

At each axial step:
  * Tg, Tga, Tabs, Tins are solved by local Gauss-Seidel iteration (the
    radiative/convective coefficients between them depend on temperature,
    so the local 4x4 system is mildly nonlinear).
  * Tfluid is marched forward one step using the discretized steady-state
    energy balance on the air (forced convection from absorber+fins and
    from insulation into the flowing air), consistent with Eq. (6)/(8)/(9).

DISCLOSED RECONSTRUCTION NOTE: Eq. (5) of the source paper is not fully
legible after OCR extraction (some symbols were garbled/duplicated).
We reconstruct the absorber energy balance from first principles using
the clearly-legible pieces of the paper: the fin-enhanced absorber-to-fluid
heat exchange of Eq. (8), the fin efficiency of Eq. (9), and standard
radiative/convective exchange with the glass and insulation layers. This
reconstruction is validated against the paper's own reported baseline
result (Table 11: L/W=2, D2=0.03 m, nf=24 -> Tout=61.16 C, eta_en=44.73%,
IP=1171 W at G=900 W/m^2, Tamb=25 C) before being trusted for anything else.
"""

import numpy as np
from thermal_model import (
    FixedProperties, DesignVariables, OperatingConditions,
    swinbank_sky_temperature, radiative_coeff, radiative_coeff_sky,
    h_glass_ambient, rayleigh_number, nusselt_hollands, h_interlayer,
    fin_efficiency, natural_convection_mdot,
)


def geometry_from_design(props: FixedProperties, dv: DesignVariables):
    """Recover L and W from the aspect ratio.

    ASSUMPTION (confirmed by the direction of the IP variation across
    Table 5): length L is held fixed at the experimental-rig value
    (L = 2 m), and width W = L / (L/W) is varied with the aspect ratio.
    This means absorber area A = L*W SHRINKS as L/W grows, which is the
    only assumption consistent with the reported IP pattern in Table 5:
    IP is HIGHEST at L/W=1 (largest area, ~1700-1760 W) and LOWEST at
    L/W=3 (smallest area in the tested range, ~570-590 W), tracking
    absorber area (and hence absorbed solar power Qs) directly. The two
    earlier candidate assumptions (area held constant; width held
    constant) were tested and rejected during validation against Table 5,
    since both produced the wrong sign/direction for how IP moves with
    L/W. This assumption -- and the elimination of the other two -- is
    disclosed in the manuscript's Methodology section."""
    L = 2.0  # the experimental-rig length, Table 2
    W = L / dv.LW_ratio
    return L, W


def solve_sah(props: FixedProperties, dv: DesignVariables, oc: OperatingConditions,
              N=60, max_outer=60, tol_mdot=1e-5, max_inner=40, tol_inner=1e-4,
              verbose=False):
    """
    Solve the steady-state finned SAH model.

    Returns a dict with: T_out (K), T_fluid_profile (K, length N+1),
    mdot (kg/s), and per-node arrays for Tg, Tga, Tabs, Tins along the duct.
    """
    L, W = geometry_from_design(props, dv)
    if getattr(props,'W_override',None): W = props.W_override
    D2 = dv.D2
    nf = max(dv.n_fins, 0)
    dx = L / N

    Tamb_K = oc.Tamb_K
    Ts = swinbank_sky_temperature(Tamb_K)
    h_g_amb = h_glass_ambient(oc.Wv)

    # contact areas (per unit length dx, i.e. widths, in m) -----------------
    # base absorber-to-fluid contact (no fins) = W
    A_abs_base = W
    # fin contact area: per the legible fragment of Eq. (5), the coefficient
    # multiplying h_abs,fluid*(T_fluid - T_abs) takes the form
    # [2*D2*(nf-1)*eta_f + W], i.e. (nf-1) rather than nf fin-gap surfaces.
    hf = getattr(props,'hf',None) or D2
    A_fin = 2.0 * hf * max(nf - 1, 0)
    # insulation-to-fluid contact = W (plain, no fins)
    A_ins_base = W

    # inlet/outlet duct cross-sectional areas for Eq. 19 (So=Si for a
    # constant-section duct in this simplified geometry)
    So = W * D2
    Si = W * D2

    # initial guess for mass flow rate
    mdot = 0.01

    T_fluid_mean_K = Tamb_K + 10.0  # initial guess

    for outer_iter in range(max_outer):
        # --- march along the duct with the current mdot --------------------
        Tfluid = np.zeros(N + 1)
        Tfluid[0] = Tamb_K

        Tg_arr = np.zeros(N)
        Tga_arr = np.zeros(N)
        Tabs_arr = np.zeros(N)
        Tins_arr = np.zeros(N)

        # local initial guesses (reused/updated node to node for speed)
        Tg = Tamb_K + 15.0
        Tga = Tamb_K + 20.0
        Tabs = Tamb_K + 30.0
        Tins = Tamb_K + 15.0

        for i in range(N):
            Tf = Tfluid[i]

            # local Gauss-Seidel iteration for Tg, Tga, Tabs, Tins ----------
            for _ in range(max_inner):
                Tg_old, Tga_old, Tabs_old, Tins_old = Tg, Tga, Tabs, Tins

                # radiative coefficients (function of current T guesses)
                Rg_abs = radiative_coeff(Tabs, Tg, props.eps_abs, props.eps_g)
                Rg_amb = radiative_coeff_sky(Tg, Ts, Tamb_K, props.eps_g)
                Rabs_ins = radiative_coeff(Tabs, Tins, props.eps_abs, props.eps_ins)

                # air-gap convection (D1 spacing) -> Hollands correlation
                T_film_gap = 0.5 * (Tg + Tabs)
                Ra_D1 = rayleigh_number(props, abs(Tabs - Tg), props.D1, T_film_gap)
                Nu_gap = nusselt_hollands(Ra_D1, oc.theta_rad)
                h_ga = h_interlayer(props, Nu_gap, props.D1)  # used g<->ga and abs<->ga

                # duct convection (D2 spacing) -> Hollands correlation
                T_film_duct = 0.5 * (Tabs + Tf)
                Ra_D2 = rayleigh_number(props, abs(Tabs - Tf), D2, T_film_duct)
                Nu_duct = nusselt_hollands(Ra_D2, oc.theta_rad)
                h_duct = props.kh * h_interlayer(props, Nu_duct, D2)  # abs<->fluid and ins<->fluid (kh = calibration factor)

                eta_fin = fin_efficiency(h_duct, hf, props.k_f, props.delta_f)

                # --- glass (Eq. 3, steady state) ---
                num_g = (props.alpha_g * oc.G + h_g_amb * Tamb_K
                         + h_ga * Tga + Rg_abs * Tabs + Rg_amb * Tamb_K)
                den_g = h_g_amb + h_ga + Rg_abs + Rg_amb
                Tg = num_g / den_g

                # --- air gap (Eq. 4, steady state) ---
                Tga = (h_ga * Tg + h_ga * Tabs) / (2.0 * h_ga)

                # --- insulation (Eq. 7, steady state) ---
                U_ins = props.k_ins / props.delta_ins
                num_ins = Rabs_ins * Tabs + h_duct * Tf + U_ins * Tamb_K
                den_ins = Rabs_ins + h_duct + U_ins
                Tins = num_ins / den_ins

                # --- finned absorber (reconstructed steady-state balance) ---
                # absorbed solar + radiative/convective exchange with glass &
                # air gap + fin-enhanced convection to fluid (Eq. 8/9) +
                # radiative exchange with insulation
                A_contact_eff = A_abs_base + A_fin * eta_fin  # Eq. 8 structure
                num_abs = (props.alpha_abs * props.tau_g * oc.G * W
                           + h_ga * Tga * W
                           + Rg_abs * Tg * W
                           + h_duct * A_contact_eff * Tf
                           + Rabs_ins * Tins * W)
                den_abs = (h_ga * W + Rg_abs * W + h_duct * A_contact_eff
                           + Rabs_ins * W)
                Tabs = num_abs / den_abs

                if (abs(Tg - Tg_old) < tol_inner and abs(Tga - Tga_old) < tol_inner
                        and abs(Tabs - Tabs_old) < tol_inner
                        and abs(Tins - Tins_old) < tol_inner):
                    break

            Tg_arr[i], Tga_arr[i], Tabs_arr[i], Tins_arr[i] = Tg, Tga, Tabs, Tins

            # --- march the fluid one step forward (steady energy balance) ---
            q_abs_to_fluid = h_duct * A_contact_eff * (Tabs - Tf)  # W (per dx "slice")
            q_ins_to_fluid = h_duct * A_ins_base * (Tins - Tf)
            if mdot > 1e-9:
                dT = (q_abs_to_fluid + q_ins_to_fluid) * dx / (mdot * props.C_air)
            else:
                dT = 0.0
            Tfluid[i + 1] = Tf + dT

        T_out_K = Tfluid[-1]
        T_fluid_mean_K_new = Tfluid.mean()

        # --- update mass flow rate (Eq. 19) and check outer convergence ----
        mdot_new = getattr(props,'mdot_fixed',None) or natural_convection_mdot(props, oc, L, So, Si, T_fluid_mean_K_new)
        # relaxed update for stability
        mdot_updated = 0.5 * mdot + 0.5 * mdot_new

        if verbose:
            print(f"outer {outer_iter}: mdot={mdot_updated:.6f} kg/s, "
                  f"Tout={T_out_K - 273.15:.2f} C, Tf_mean={T_fluid_mean_K_new - 273.15:.2f} C")

        if abs(mdot_updated - mdot) < tol_mdot:
            mdot = mdot_updated
            T_fluid_mean_K = T_fluid_mean_K_new
            break

        mdot = mdot_updated
        T_fluid_mean_K = T_fluid_mean_K_new

    return {
        "L": L, "W": W, "D2": D2, "n_fins": nf,
        "T_out_K": T_out_K, "T_out_C": T_out_K - 273.15,
        "T_fluid_profile_K": Tfluid,
        "T_fluid_mean_K": T_fluid_mean_K,
        "mdot": mdot,
        "Tg_arr": Tg_arr, "Tga_arr": Tga_arr, "Tabs_arr": Tabs_arr, "Tins_arr": Tins_arr,
        "outer_iters": outer_iter + 1,
    }
