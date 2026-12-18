"""Step 4d: check the synthetic duty cycle against a measured e-rickshaw current log (author's own test run).

Data: data/own_rickshaw/normal_operation_current_1hz.csv (released with this repository): the "Normal Operation"
columns of the authors' test-run log; the "IEMS Operation" columns of the original log belong to another study and are
neither used nor released. 1 Hz battery current, 4320 s (72 min), no voltage,
speed or temperature channels. The author read the pack voltage twice on the vehicle's meter (not logged): 54.5 V at
the start (fully charged) and 48.5 V at the end, when the rickshaw had become too weak to drive on. The set was four
12 V lead-acid batteries, 3.5 months old, with no Ah rating printed on them. Battery power is therefore P = V_sys * I with an assumed system voltage
V_sys = 48 V (4 x 12 V easy-bike pack); 44 V and 52 V bound the terminal-voltage range of the pack.

Outputs: results/measured_cycle.json, paper/figs/fig06c_measured_cycle.{pdf,png}
"""
import os, csv
import numpy as np
from common import ROOT, save_json, load_json, savefig, plt, C
from packsim import simulate_day
from lifesim import sim_lfp, sim_la, BASE

V_SYS, V_LO, V_HI = 48.0, 44.0, 52.0
I_OFF = 0.85            # A: at or below this the motor is off (threshold used in the log itself)
HOURS = 8.0
from lifesim import E_LFP_STD, E_LA_STD

# ---------------- load the Normal Operation log (time_s, current_A, corrected_current_A, state)
path = os.path.join(ROOT, "data", "own_rickshaw", "normal_operation_current_1hz.csv")
t, I = [], []
with open(path, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        t.append(float(r["time_s"])); I.append(float(r["current_A"]))
t = np.array(t); I = np.array(I)
assert np.all(np.diff(t) == 1.0) and (I >= 0).all()
n = len(I)

# ---------------- statistics of the measured log
moving = I > I_OFF
traction = I > 5.0
edges = np.diff(np.r_[0, traction.astype(int), 0])
bursts = np.where(edges == -1)[0] - np.where(edges == 1)[0]
meas = dict(
    n_s=n, duration_min=n / 60, Ah=I.sum() / 3600, I_mean=I.mean(), I_rms=np.sqrt((I ** 2).mean()),
    I_p95=np.percentile(I, 95), I_max=I.max(), frac_motor_off=1 - moving.mean(), frac_traction=traction.mean(),
    I_idle_on=float(np.median(I[moving & ~traction])), n_bursts=len(bursts), burst_median_s=float(np.median(bursts)),
    first_half_mean=I[: n // 2].mean(), second_half_mean=I[n // 2:].mean(),
)
P = V_SYS * I
meas.update(P_mean_W=P.mean(), P_p95_W=np.percentile(P, 95), P_max_W=P.max(),
            E_run_Wh=P.sum() / 3600, E_day_kWh=P.mean() * HOURS / 1000,
            E_day_lo_kWh=V_LO * I.mean() * HOURS / 1000, E_day_hi_kWh=V_HI * I.mean() * HOURS / 1000)

# ---------------- synthetic cycle (step 4) for comparison
duty = load_json("duty_cycle.json")
import pandas as pd
from common import PROC
syn = pd.read_csv(os.path.join(PROC, "rickshaw_cycle_1h.csv"))
Ps = syn.P_batt_W.values
synth = dict(P_mean_W=Ps.mean(), P_p95_W=np.percentile(Ps, 95), P_max_W=Ps.max(),
             frac_zero=float(np.mean(Ps <= V_SYS * I_OFF)), E_day_kWh=duty["E_day_kWh"])

# ---------------- pack ECM/thermal simulation with the measured power trace repeated over an 8 h shift
P_day = np.resize(P, int(HOURS * 3600))
pack = [simulate_day(P_day, E) for E in (4.0, E_LFP_STD, 6.0, 8.0)]
pack_syn = {round(r["E_nom"], 2): r for r in duty["pack"]}
syn_512 = simulate_day(np.tile(Ps, int(HOURS)), E_LFP_STD)

# ---------------- ageing and cost with the measured daily energy (km_day kept at the base value: no speed log)
m_field = load_json("scenarios.json")["m_field"]


def scenarios(E_day, scaled):
    """scaled=False: the standard pack sizes of the paper; scaled=True: both packs sized in proportion to the
    daily energy (same rule as the Monte Carlo of step 6), so that the design DoD is unchanged."""
    k = E_day / BASE["E_day"] if scaled else 1.0
    Ela, Elfp = E_LA_STD * k, E_LFP_STD * k
    o = {}
    o["S1"] = sim_la(Ela, E_day=E_day)
    o["S2"] = sim_lfp(Elfp, 0.9, 0, E_day=E_day)
    o["S2s"] = sim_lfp(Elfp, 0.9, 1, E_day=E_day)
    o["S2f"] = sim_lfp(Elfp, 0.9, 0, E_day=E_day, f_cal=m_field, f_cyc=m_field)
    out = {s: dict(life_y=float(v["first_life"][0]), lcos=float(v["lcos"][0]), cost_per_km=float(v["cost_per_km"][0]),
                   n_repl_10y=int(v["n_repl"][0])) for s, v in o.items()}
    out.update(E_day=E_day, E_la=Ela, E_lfp=Elfp, lfp_over_la_lcos=out["S2"]["lcos"] / out["S1"]["lcos"],
               sched_gain=out["S2s"]["life_y"] / out["S2"]["life_y"] - 1)
    return out


age = {"synthetic": scenarios(BASE["E_day"], False)}
for lab, E in (("measured", meas["E_day_kWh"]), ("measured_44V", meas["E_day_lo_kWh"]), ("measured_52V", meas["E_day_hi_kWh"])):
    age[lab + "_fixed"] = scenarios(E, False)
    age[lab + "_scaled"] = scenarios(E, True)

print("measured:", {k: round(float(v), 3) for k, v in meas.items()})
print("synthetic:", {k: round(float(v), 3) for k, v in synth.items()})
for r in pack:
    print(f"pack {r['E_nom']:.2f} kWh: DoD {r['dod']:.3f}  Cmax {r['Cmax']:.3f}  dT {r['dT_max']:.2f} K  eta {r['eta_rt']:.4f}")
print(f"synthetic 5.12 kWh: DoD {syn_512['dod']:.3f}  Cmax {syn_512['Cmax']:.3f}  dT {syn_512['dT_max']:.2f} K")
for k, v in age.items():
    print(k, {s: (round(x["life_y"], 2), round(x["lcos"], 2)) for s, x in v.items() if isinstance(x, dict)},
          "LFP/LA LCOS", round(v["lfp_over_la_lcos"], 3), "sched gain", round(v["sched_gain"], 3),
          "sizes", round(v["E_la"], 2), round(v["E_lfp"], 2))

# ---------------- field observation of the set (owner's meter, two readings; not a capacity test)
V_START, V_END, AGE_MO = 54.5, 48.5, 3.5
V_MID = 0.5 * (V_START + V_END)
field = dict(V_start=V_START, V_end=V_END, set_age_months=AGE_MO, ended="vehicle too weak to drive",
             Ah_delivered=meas["Ah"], V_mid=V_MID, E_delivered_Wh=meas["Ah"] * V_MID,
             V_per_battery_end=V_END / 4, power_factor_vs_48V=V_MID / V_SYS,
             share_of_rating={f"{a} Ah": meas["Ah"] / a for a in (75, 100, 130, 160)},
             E_rated_kWh={f"{a} Ah": 48 * a / 1000 for a in (75, 100, 130, 160)})
print("field:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in field.items()})

save_json(dict(source="data/own_rickshaw/normal_operation_current_1hz.csv (Normal Operation run)", field_observation=field,
               V_sys=V_SYS, V_band=[V_LO, V_HI], I_off=I_OFF, measured=meas, synthetic=synth,
               pack_measured=pack, pack_synthetic_512=syn_512, ageing=age, m_field=m_field), "measured_cycle.json")

# ---------------- figure
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
w = 1200
tt = np.arange(w) / 60
ax[0].plot(tt, P[:w] / 1000, color=C["blue"], lw=0.7, label=f"Measured (I $\\times$ {V_SYS:.0f} V)")
ax[0].plot(tt, Ps[:w] / 1000, color=C["orange"], lw=0.7, ls="--", label="Synthetic (step 4)")
ax[0].set_xlabel("Time (min)"); ax[0].set_ylabel("Battery power (kW)")
ax[0].set_title("(a) First 20 min of each cycle"); ax[0].legend(frameon=False, loc="upper right", fontsize=6.5)
for x, col, ls, lab in ((P, C["blue"], "-", "Measured, 72 min"), (Ps, C["orange"], "--", "Synthetic, 60 min")):
    xs = np.sort(x) / 1000
    ax[1].plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=col, ls=ls, label=lab)
    ax[1].axvline(x.mean() / 1000, color=col, ls=":", lw=0.9)
ax[1].set_xlabel("Battery power (kW)"); ax[1].set_ylabel("Cumulative fraction of time")
ax[1].set_title("(b) Power distribution (dotted: means)"); ax[1].legend(frameon=False, loc="lower right", fontsize=6.5)
fig.tight_layout(); savefig(fig, "fig06c_measured_cycle")
