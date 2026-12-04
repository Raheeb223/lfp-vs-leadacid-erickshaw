"""Semi-empirical LFP/graphite capacity-fade model (calendar + cycle superposition).

Calendar:  q_cal = a_c * exp(-Ea_c/R (1/T - 1/Tref)) * (1 + s1*SOC**s2) * t_h**z_c
Cycle:     q_cyc = b0 * exp(-Ea_y/R (1/T - 1/Tref)) * (1 + b1*(DoD-0.8)) * exp(b2*(Cm-1)) * FEC**z_y
Total relative capacity  q = 1 - q_cal - q_cyc.
Varying stress is handled with the 'virtual time / virtual throughput' (state) form.
"""
import numpy as np

R_GAS = 8.314
T_REF = 298.15
CAL_NAMES = ["ln_ac", "Ea_c", "s1", "s2", "z_c"]
CYC_NAMES = ["ln_b0", "Ea_y", "b1", "b2", "z_y"]


def k_cal(p, T_C, SOC):
    ln_ac, Ea_c, s1, s2, _ = p
    T = np.asarray(T_C) + 273.15
    return np.exp(ln_ac) * np.exp(-Ea_c / R_GAS * (1 / T - 1 / T_REF)) * (1 + s1 * np.clip(SOC, 0, 1) ** s2)


def q_cal(p, t_h, T_C, SOC):
    return k_cal(p, T_C, SOC) * np.asarray(t_h) ** p[4]


def k_cyc(p, T_C, DoD, Cm):
    ln_b0, Ea_y, b1, b2, _ = p
    T = np.asarray(T_C) + 273.15
    return np.exp(ln_b0) * np.exp(-Ea_y / R_GAS * (1 / T - 1 / T_REF)) * np.clip(1 + b1 * (np.asarray(DoD) - 0.8), 1e-3, None) * np.exp(b2 * (np.asarray(Cm) - 1))


def q_cyc(p, FEC, T_C, DoD, Cm):
    return k_cyc(p, T_C, DoD, Cm) * np.asarray(FEC) ** p[4]


def step_state(Q, k, dX, z):
    """Advance a power-law loss Q = k X^z by dX under (possibly new) stress factor k.
    Works element-wise on arrays (vectorised Monte Carlo)."""
    k = np.maximum(k, 1e-12)
    X_eq = np.where(Q > 0, (np.maximum(Q, 0) / k) ** (1 / z), 0.0)
    return k * (X_eq + dX) ** z
