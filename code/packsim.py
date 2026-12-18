"""Pack-level 1RC ECM + lumped thermal simulation of one operating day (shared by steps 4 and 4d).

The cell-level 1RC model from step 3 is scaled to a 16S LFP pack (51.2 V nominal) by holding R*Q constant.
"""
import os
import numpy as np, pandas as pd
from common import load_json, PROC

NS = 16
_ecm = load_json("ecm_fit.json")
R0Q, R1Q, TAU = _ecm["R0Q_ohmAh"], _ecm["R1Q_ohmAh"], _ecm["tau1_s"]
_ocv = pd.read_csv(os.path.join(PROC, "a123_ocv25.csv"))


def ocv(s):
    return np.interp(np.clip(s, 0, 1), _ocv.soc, _ocv.ocv)


def simulate_day(P, E_nom_kWh, soc0=1.0, T_amb=28.0, P_charge_W=None, soh=1.0, trace=False):
    """Discharge the pack with the 1 Hz battery-power series P (W), then CC-charge back to soc0.
    soh scales the usable capacity only (resistance growth is not modelled: no fitted data).
    Returns energy flows, loss and temperature rise; with trace=True also the 1 s time series
    (values at the start of each step, the same instants Simulink logs)."""
    Q_nom = E_nom_kWh * 1000 / (NS * 3.2)  # Ah
    R0 = NS * R0Q / Q_nom; R1 = NS * R1Q / Q_nom
    Q = Q_nom * soh
    tr = [] if trace else None
    soc, v1, Ts = soc0, 0.0, T_amb
    mcp = 9.0 * E_nom_kWh * 1000.0     # J/K: pack mass ~9 kg/kWh x ~1000 J/(kg K)
    hA = 0.5 * E_nom_kWh               # W/K, enclosed under-seat box (assumption)
    Ein = Eout = Eloss = 0.0; vmin = 9e9; Imax = 0.0; Tmax = Ts
    a = np.exp(-1 / TAU)
    for p in P:
        Voc = NS * ocv(soc)
        # solve P = I*(Voc - v1 - I R0) for discharge current I>0
        disc = (Voc - v1) ** 2 - 4 * R0 * p
        I = ((Voc - v1) - np.sqrt(max(disc, 0))) / (2 * R0)
        vt = Voc - v1 - I * R0
        loss = I ** 2 * R0 + v1 * I
        if trace:
            tr.append((len(tr), soc, vt, I, Ts))
        v1 = a * v1 + R1 * (1 - a) * I
        soc -= I / 3600 / Q
        Eout += p / 3600; Eloss += loss / 3600
        Ts += (loss - hA * (Ts - T_amb)) / mcp
        vmin = min(vmin, vt); Imax = max(Imax, I); Tmax = max(Tmax, Ts)
    soc_end = soc
    Eloss_dis = Eloss
    if P_charge_W is None:
        P_charge_W = 0.2 * E_nom_kWh * 1000  # 0.2C
    t_ch = 0
    while soc < soc0:
        Voc = NS * ocv(soc)
        I = P_charge_W / (Voc + v1)  # approx
        vt = Voc + v1 + I * R0
        p = vt * I
        loss = I ** 2 * R0 + v1 * I
        if trace:
            tr.append((len(tr), soc, vt, -I, Ts))
        v1 = a * v1 + R1 * (1 - a) * I
        soc += I / 3600 / Q
        Ein += p / 3600; Eloss += loss / 3600; t_ch += 1
        Ts += (loss - hA * (Ts - T_amb)) / mcp
        Tmax = max(Tmax, Ts)
    out = dict(E_nom=E_nom_kWh, Eout_Wh=Eout, Ein_Wh=Ein, eta_rt=Eout / Ein, dod=soc0 - soc_end, vmin_cell=vmin / NS,
               Imax_A=Imax, Cmax=Imax / Q_nom, Cavg_dis=np.mean(P) / (NS * 3.2) / Q_nom, t_charge_h=t_ch / 3600, dT_max=Tmax - T_amb,
               eta_dis=Eout / (Eout + Eloss_dis) if Eout > 0 else 1.0)
    if trace:
        out["trace"] = pd.DataFrame(tr, columns=["t_s", "soc", "v_pack", "I_A", "T_C"])
    return out
