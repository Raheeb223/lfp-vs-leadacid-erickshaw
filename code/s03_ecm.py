"""Step 3: equivalent-circuit (Thevenin) model of an LFP/graphite cell, identified on the
CALCE A123 APR18650M1A data. OCV from the C/20 test; R0-R1C1 (and R0-2RC for
comparison) fitted on the DST profile and validated on held-out US06 and FUDS profiles.
"""
import os, glob
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from common import RAW, PROC, save_json, savefig, plt, C

CAL = os.path.join(RAW, "calce")


def read_sheet(f):
    d = pd.read_excel(f, sheet_name=None)
    key = [k for k in d if k.startswith("Channel")][0]
    return d[key]


# ---------------------------------------------------------------- OCV-SOC at 25 degC (cell A1-007)
ocv_f = glob.glob(os.path.join(CAL, "A123_OCV25*", "*", "A1-007-OCV-25*.xlsx"))[0]
o = read_sheet(ocv_f)
dis = o[(o.Step_Index == 5)]
chg = o[(o.Step_Index == 7)]
Q_cell = dis["Discharge_Capacity(Ah)"].max() - dis["Discharge_Capacity(Ah)"].min()
soc_d = 1 - (dis["Discharge_Capacity(Ah)"] - dis["Discharge_Capacity(Ah)"].min()) / Q_cell
soc_c = (chg["Charge_Capacity(Ah)"] - chg["Charge_Capacity(Ah)"].min()) / Q_cell
grid = np.linspace(0, 1, 201)
v_d = np.interp(grid, soc_d.values[::-1], dis["Voltage(V)"].values[::-1])
v_c = np.interp(grid, soc_c.values, chg["Voltage(V)"].values)
ocv = 0.5 * (v_d + v_c)
hyst = 0.5 * (v_c - v_d)
pd.DataFrame(dict(soc=grid, ocv=ocv, v_dis=v_d, v_chg=v_c)).to_csv(os.path.join(PROC, "a123_ocv25.csv"), index=False)
print(f"Q_cell (C/20) = {Q_cell:.4f} Ah; mean half-hysteresis 20-80% SOC = {1000*hyst[(grid>0.2)&(grid<0.8)].mean():.1f} mV")


def ocv_f_(s):
    return np.interp(np.clip(s, 0, 1), grid, ocv)


def simulate(p, t, I, soc0, Q, n_rc):
    R0 = p[0]
    Rs = p[1::2][:n_rc]; taus = p[2::2][:n_rc]
    dt = np.diff(t, prepend=t[0])
    soc = soc0 + np.cumsum(I * dt) / 3600 / Q
    V1 = np.zeros((len(t), n_rc))
    v = np.zeros(n_rc)
    for k in range(1, len(t)):
        a = np.exp(-dt[k] / taus)
        v = a * v + Rs * (1 - a) * I[k - 1]
        V1[k] = v
    return ocv_f_(soc) + R0 * I + V1.sum(1), soc


def segments(df):
    """Return dict name -> (t, I, V) for the three dynamic discharge profiles, in file order."""
    g = df.groupby("Step_Index").agg(n=("Step_Index", "size"), I=("Current(A)", "mean"))
    steps = g[(g.n > 2000) & (g.I < -0.05)].index.tolist()
    names = ["DST", "US06", "FUDS"]
    out = {}
    for nm, st in zip(names, steps):
        s = df[df.Step_Index == st]
        t = s["Test_Time(s)"].values - s["Test_Time(s)"].values[0]
        out[nm] = (t, s["Current(A)"].values, s["Voltage(V)"].values, s.get("Temperature (C)_1", pd.Series(np.nan, index=s.index)).values)
    return out


results = {}
store = {}
for temp in (25, 40):
    f = glob.glob(os.path.join(CAL, f"A123_DST-US06-FUDS-{temp}", "*", f"A1-007-DST-US06-FUDS-{temp}*.xlsx"))[0]
    seg = segments(read_sheet(f))
    t, I, V, _ = seg["DST"]
    for n_rc in (1, 2):
        p0 = [0.08, 0.02, 30.0] + ([0.02, 600.0] if n_rc == 2 else [])
        lb = [1e-4, 1e-5, 1.0] + ([1e-5, 60.0] if n_rc == 2 else [])
        ub = [0.5, 0.5, 300.0] + ([0.5, 5000.0] if n_rc == 2 else [])
        mask = None

        def r(p):
            vm, soc = simulate(np.array(p), t, I, 1.0, Q_cell, n_rc)
            w = (soc > 0.1)
            return (vm - V)[w]
        s = least_squares(r, p0, bounds=(lb, ub), x_scale="jac")
        p = s.x
        row = dict(T=temp, n_rc=n_rc, params=p.tolist())
        for nm, (tt, II, VV, _) in seg.items():
            vm, soc = simulate(p, tt, II, 1.0, Q_cell, n_rc)
            w = soc > 0.1
            row[f"rmse_{nm}_mV"] = 1000 * np.sqrt(np.mean((vm - VV)[w] ** 2))
            row[f"max_{nm}_mV"] = 1000 * np.max(np.abs(vm - VV)[w])
            row[f"rmse_full_{nm}_mV"] = 1000 * np.sqrt(np.mean((vm - VV) ** 2))
            store[(temp, n_rc, nm)] = (tt, VV, vm, soc, II)
        results[f"T{temp}_RC{n_rc}"] = row
        print(row)

# Round-trip energy efficiency of the identified 1RC cell model for a rickshaw-like C-rate
p1 = np.array(results["T25_RC1"]["params"])
save_json(dict(Q_cell_Ah=Q_cell, results=results, R0_ohm=p1[0], R1_ohm=p1[1], tau1_s=p1[2],
               R0Q_ohmAh=p1[0] * Q_cell, R1Q_ohmAh=p1[1] * Q_cell,
               hysteresis_half_mV=float(1000 * hyst[(grid > 0.2) & (grid < 0.8)].mean())), "ecm_fit.json")

# Figure: OCV + validation traces (US06 and FUDS at 25 degC, 1RC)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1, 1.4, 1.4]))
ax[0].plot(grid * 100, v_d, color=C["orange"], lw=1, ls="--", label="C/20 discharge")
ax[0].plot(grid * 100, v_c, color=C["red"], lw=1, ls=":", label="C/20 charge")
ax[0].plot(grid * 100, ocv, color=C["blue"], label="OCV (mean)")
ax[0].set_ylim(2.9, 3.6); ax[0].set_xlabel("SOC (%)"); ax[0].set_ylabel("Voltage (V)"); ax[0].legend(frameon=False); ax[0].set_title("(a) OCV, 25 °C")
for a, nm, lab in ((ax[1], "US06", "(b)"), (ax[2], "FUDS", "(c)")):
    tt, VV, vm, soc, II = store[(25, 1, nm)]
    w = (tt / 60 > 30) & (tt / 60 < 36)
    a.plot(tt[w] / 60, VV[w], color=C["black"], lw=0.9, label="Measured")
    a.plot(tt[w] / 60, vm[w], color=C["orange"], lw=0.9, ls="--", label="1RC model")
    r_ = results["T25_RC1"]
    a.set_title(f"{lab} {nm} held-out, RMSE {r_[f'rmse_{nm}_mV']:.1f} mV")
    a.set_xlabel("Time (min)"); a.legend(frameon=False, loc="lower left")
ax[1].set_ylabel("Terminal voltage (V)")
fig.tight_layout(); savefig(fig, "fig05_ecm_validation")
