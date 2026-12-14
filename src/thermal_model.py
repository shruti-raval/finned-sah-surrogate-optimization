"""
Steady-state correlation-based thermal model of a finned solar air heater (SAH).

Replicates the analytical model of:
    Benhamza, A., Boubekri, A., Atia, A., El Ferouali, H., Hadibi, T., Arici, M.,
    Abdenouri, N. (2021). "Multi-objective design optimization of solar air heater
    for food drying based on energy, exergy and improvement potential."
    Renewable Energy, 169, 1190-1209. https://doi.org/10.1016/j.renene.2021.01.086

All equation numbers referenced in comments/docstrings (Eq. N) refer to this paper.

Five components (nodes across the SAH cross-section), per Fig. 6 of the paper:
    g    : glass cover
    ga   : air gap between absorber and glass
    abs  : finned absorber plate
    fluid: flowing air in the duct (marches along x, the flow direction)
    ins  : insulation

The duct is discretized into N segments along the flow direction (x). At each
x-step, the glass/air-gap/absorber/insulation temperatures are solved as a local
algebraic (steady-state) system; the fluid temperature is marched downstream
using the discretized advection energy balance (Eq. 6). The whole system is
wrapped in an outer iteration because the natural-convection mass flow rate
(Eq. 19) depends on the mean fluid temperature, which is itself an output.

DISCLOSED ASSUMPTION: the paper's design-of-experiments varies the aspect ratio
L/W without stating how L and W are individually recovered from a given ratio.
Here the collector LENGTH is held fixed at the rig value (L = 2 m, Table 2; it is
varied only in generalisation_study.py through props.L_rig) and the width follows
from the aspect ratio, W = L / (L/W). The absorber area A = L*W = L^2/(L/W) is
therefore NOT constant: it falls as the aspect ratio rises (4.0 m^2 at L/W = 1).
This choice is stated in the Methodology section of the manuscript.

Flow model and friction: the mass flow of Eq. 19 uses the buoyant head, the
outlet/inlet area ratio and an effective flow coefficient Cd that is fitted to a
finned rig (src/validation_rig). Cd therefore carries the average losses of that
rig, but the fin-channel friction of a given design is NOT fed back into the flow
solution. The friction share (analysis_review.py, friction_share) is a
post-processing indicator only.
"""

import numpy as np
from dataclasses import dataclass, field

SIGMA = 5.67e-8  # Stefan-Boltzmann constant, W/m^2.K^4 (Eq. 12)
RS = 287.058     # specific gas constant for air, J/kg.K (used in exergy Eq. 29)


# ---------------------------------------------------------------------------
# Fixed thermophysical properties & geometric dimensions (Table 2)
# ---------------------------------------------------------------------------
@dataclass
class FixedProperties:
    # Absorber area of the experimental rig (used to recover L, W from L/W). [m^2]
    A_rig: float = 2.0  # L=2 m, W=1 m -> A = 2 m^2

    # Glass
    tau_g: float = 0.90       # transmission coefficient
    alpha_g: float = 0.04     # absorption coefficient (glass)
    eps_g: float = 0.85       # emissivity (glass)
    delta_g: float = 0.006    # thickness, m (Table 2, first delta_g row)
    rho_g: float = 2500.0     # kg/m^3
    C_g: float = 720.0        # J/kg.K

    # Absorber
    alpha_abs: float = 0.6796  # effective absorptivity (lumped optical factor, fitted to Fakoor Pakdaman rig; tau_g*alpha_abs = 0.6116)
    eps_abs: float = 0.8      # emissivity
    delta_abs: float = 0.0005 # thickness, m
    rho_abs: float = 2689.0   # kg/m^3
    C_abs: float = 897.0      # J/kg.K
    k_f: float = 390.0        # fin thermal conductivity, W/m.K
    delta_f: float = 0.001    # fin thickness, m (Table 2, second "delta_g" row -> fin thickness)

    # Insulation
    k_ins: float = 0.035      # W/m.K
    eps_ins: float = 0.6
    delta_ins: float = 0.04   # m
    rho_ins: float = 30.0     # kg/m^3
    C_ins: float = 1000.0     # J/kg.K

    # Air gap
    D1: float = 0.05          # air gap height, m

    # Air properties (approx., evaluated near ambient/operating conditions)
    rho_air: float = 1.1774   # kg/m^3 (at ~300 K, 1 atm)
    C_air: float = 1006.0     # J/kg.K
    k_air: float = 0.02624    # W/m.K
    nu_air: float = 1.568e-5  # m^2/s (kinematic viscosity)
    Pr_air: float = 0.708
    alpha_diff_air: float = 2.216e-5  # thermal diffusivity, m^2/s

    Cd: float = 0.052007      # effective flow coefficient (Eq. 19), fitted to Fakoor Pakdaman rig
    kh: float = 0.269407      # multiplier on duct convection coefficient, fitted to Fakoor Pakdaman rig


@dataclass
class DesignVariables:
    """The three design/decision variables varied in the optimization study."""
    LW_ratio: float   # aspect ratio L/W  (Table 4: range 1-5)
    D2: float         # air-duct height, m (Table 4: range 0.02-0.2)
    n_fins: int       # number of fins (Table 4: range 0-60)


@dataclass
class OperatingConditions:
    """Fixed operating conditions used throughout the optimization study (Table 3)."""
    G: float = 900.0       # solar radiation, W/m^2
    Tamb_C: float = 25.0   # ambient temperature, deg C
    theta_deg: float = 30.0  # tilt angle, degrees
    Wv: float = 5.0        # wind velocity, m/s

    @property
    def Tamb_K(self):
        return self.Tamb_C + 273.15

    @property
    def theta_rad(self):
        return np.deg2rad(self.theta_deg)


def swinbank_sky_temperature(Tamb_K):
    """Eq. 13: clear-sky temperature correlation (Swinbank)."""
    return 0.0552 * Tamb_K ** 1.5


def radiative_coeff(T1, T2, eps1, eps2):
    """Eq. 10/11: radiative heat transfer coefficient between two parallel
    grey surfaces with emissivities eps1, eps2 at temperatures T1, T2 (K)."""
    denom = (1.0 / eps1) + (1.0 / eps2) - 1.0
    return SIGMA * (T1 + T2) * (T1 ** 2 + T2 ** 2) / denom


def radiative_coeff_sky(Tg, Ts, Tamb, eps_g):
    """Eq. 12: radiative coefficient between glass and sky."""
    return SIGMA * eps_g * (Tg ** 4 - Ts ** 4) / (Tamb - Tg)


def h_glass_ambient(Wv):
    """Eq. 14: McAdams convective coefficient, glass to ambient."""
    return 5.67 + 3.86 * Wv


def rayleigh_number(props: FixedProperties, delta_T, D, T_film_K):
    """Eq. 18: Rayleigh number for the inclined air-gap correlation."""
    g = 9.81
    beta = 1.0 / T_film_K  # ideal-gas approx: 1/T
    return g * beta * abs(delta_T) * D ** 3 / (props.nu_air * props.alpha_diff_air)


def nusselt_hollands(Ra, theta_rad):
    """Eq. 17: Hollands et al. correlation for Nu in an inclined enclosed air
    layer, valid for Ra < 1e5, 0 < theta < 70 deg, H/L >= 12."""
    theta = theta_rad
    cos_t = np.cos(theta)

    term1 = 1.44 * (1.0 - 1708.0 / (Ra * cos_t)) if Ra * cos_t > 0 else 0.0
    term1 = max(term1, 0.0)  # [ ]+ operator: only positive part retained

    sin_term = (np.sin(1.8 * theta)) ** 1.6
    bracket2 = 1.0 - (sin_term * 1708.0) / (Ra * cos_t) if Ra * cos_t > 0 else 1.0

    term2 = term1 * bracket2

    term3_inner = (Ra * cos_t / 5830.0) ** (1.0 / 3.0) - 1.0 if Ra > 0 else -1.0
    term3 = max(term3_inner, 0.0)

    Nu = 1.0 + term2 + term3
    return max(Nu, 1.0)  # Nu can't physically fall below the conduction limit


def h_interlayer(props: FixedProperties, Nu, D):
    """Eq. 16: h = Nu * k_air / D."""
    return Nu * props.k_air / D


def fin_efficiency(h_abs_fluid, D2, k_f, delta_f):
    """Eq. 9: longitudinal fin efficiency."""
    if h_abs_fluid <= 0:
        return 1.0
    m = np.sqrt(2.0 * h_abs_fluid / (k_f * delta_f))
    arg = (D2 / 2.0) * m
    if arg < 1e-8:
        return 1.0
    return np.tanh(arg) / arg


def natural_convection_mdot(props: FixedProperties, oc: OperatingConditions,
                             L, So, Si, T_fluid_mean_K):
    """Eq. 19: buoyancy-driven mass flow rate through the SAH duct."""
    Tamb_K = oc.Tamb_K
    dT = max(T_fluid_mean_K - Tamb_K, 1e-6)  # guard against non-physical negative
    num = 2.0 * 9.81 * L * np.sin(oc.theta_rad) * dT
    denom = (1.0 + (So / Si) ** 2) * Tamb_K
    velocity_term = np.sqrt(num / denom)
    return props.Cd * props.rho_air * So * velocity_term


def fin_channel_friction_coeff(a):
    """Fully developed laminar friction constant f*Re for a rectangular duct of aspect ratio a = short/long side
    (Shah and London polynomial). Used only for the post-processing friction-share indicator."""
    return 96.0 * (1 - 1.3553*a + 1.9467*a**2 - 1.7012*a**3 + 0.9564*a**4 - 0.2537*a**5)
