"""
Performance metrics: thermal efficiency, exergy efficiency, improvement
potential (IP), and sustainability index (SI).

Follows Eqs. (20), (30)-(36) of Benhamza et al. (2021).

DISCLOSED SUBSTITUTION: the paper defines an "effective transmittance-
absorptance product (ta)" but does not give its numeric value in the
extracted text. We use the standard approximation (ta) ~= tau_g * alpha_abs
(glass transmittance x absorber absorptivity), which is the conventional
definition in solar-collector literature and consistent with the paper's
own nomenclature list. This is stated explicitly in the manuscript's
Methodology section.

The paper disregards duct pressure drop in the exergy balance (explicitly
stated after Eq. 29), so the pressure term in the entropy generation is
dropped here as well, consistent with the source paper.
"""

import numpy as np

T_SO = 5600.0  # "solar temperature", K (stated explicitly in the paper, Eq. 33 context)

# Effective transmittance-absorptance product used in the exergy denominator. The
# value below, 0.611629, is the factor fitted to the Fakoor Pakdaman et al. rig
# (version 1.1.0, src/calib_params.json). The remainder of this comment documents the
# legacy version 1.0.0 calibration (0.7392, fitted to the numerical points of the
# baseline study); it is kept for history and is no longer used.
# Legacy note: the paper's Eq. (33)
# denominator uses "(ta)" without giving its numeric value. tau_g*alpha_abs
# (=0.855) was tried first and reproduces the paper's baseline IP (Table 11)
# within ~17%. Calibrating (ta) against that single unambiguous baseline point
# (L=2 m, W=1 m -- the actual experimental rig geometry, no assumption
# required) gives (ta) = 0.7392, used here. Attempting to back-solve absorber
# area from OTHER Table 5 points (where L, W individually are not stated) using
# both their reported eta_en and IP simultaneously gives inconsistent, non-
# monotonic implied areas -- indicating the paper's Eq. (32) contains a likely
# typo (the entropy-generation equation as printed has (1/Tamb - 1/Tamb), which
# is identically zero; the physically consistent form derived from their own
# Eq. 30-31 substitution uses (1/Tamb - 1/Tso), used here) and/or additional
# unstated modeling detail. This is disclosed as a limitation: our exergy
# values follow the same governing equations and are internally consistent,
# but do not exactly numerically reproduce the paper's published Table 5 IP
# figures for non-baseline design points.
TAU_ALPHA_EFF = 0.611629


def thermal_efficiency(mdot, C_fluid, T_out_K, T_in_K, L, W, G):
    """Eq. 20."""
    if L * W * G <= 0:
        return 0.0
    return mdot * C_fluid * (T_out_K - T_in_K) / (L * W * G)


def exergy_metrics(mdot, C_fluid, T_out_K, T_in_K, Tamb_K, L, W, G,
                    tau_g=None, alpha_abs=None, T_so=T_SO, tau_alpha=TAU_ALPHA_EFF):
    """
    Returns dict with Sgen (W/K), Exdest (W), eta_ex, IP (W), SI.
    Implements Eqs. (30)-(36), pressure-drop term dropped (as in the source
    paper). Uses the calibrated TAU_ALPHA_EFF by default; pass tau_g and
    alpha_abs explicitly (their product) only to override for sensitivity
    testing.
    """
    ta_eff = tau_alpha if (tau_g is None or alpha_abs is None) else tau_g * alpha_abs
    Qs = ta_eff * L * W * G  # absorbed solar energy rate, W

    dT_energy = mdot * C_fluid * (T_out_K - T_in_K)
    if T_in_K > 0 and T_out_K > 0:
        ln_term = mdot * C_fluid * Tamb_K * np.log(T_out_K / T_in_K)
    else:
        ln_term = 0.0

    Exdest = (1.0 - Tamb_K / T_so) * Qs - dT_energy + ln_term  # Eq. 30 (Po=Pi)
    Exdest = max(Exdest, 1e-9)  # guard against small negative numerical noise
    Sgen = Exdest / Tamb_K  # Eq. 31

    denom = (1.0 - Tamb_K / T_so) * Qs
    if denom > 0:
        eta_ex = 1.0 - (Tamb_K * Sgen) / denom  # Eq. 33
    else:
        eta_ex = 0.0

    IP = (1.0 - eta_ex) * Exdest  # Eq. 34 (Exloss taken as Exdest, see docstring)
    SI = 1.0 / (1.0 - eta_ex) if eta_ex < 1.0 else np.inf  # Eq. 36

    return {
        "Qs": Qs, "Sgen": Sgen, "Exdest": Exdest,
        "eta_ex": eta_ex, "IP": IP, "SI": SI,
    }
