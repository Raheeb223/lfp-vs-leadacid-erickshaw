"""Step 4: e-rickshaw duty cycle, vehicle energy model and pack-level ECM/thermal simulation.

No measured Bangladeshi drive-cycle log was available. A synthetic stop-go urban cycle is
generated whose mean speed (13 km/h) and specific energy (34 Wh/km) match published
e-rickshaw values [Lairenlakpam et al. 2017, as used by Hasan 2020]. The cell-level
1RC model from step 3 is scaled to a 16S LFP pack (51.2 V nominal) by holding R*Q constant.
"""
import numpy as np, pandas as pd
from common import save_json, load_json, savefig, plt, C, SEED, PROC
import os

rng = np.random.default_rng(SEED)

# ---------------- vehicle and cycle assumptions (see Table 3 of the paper)
V_AVG_TARGET = 13 / 3.6      # m/s, including stops
WH_PER_KM_TARGET = 34.0      # at the battery terminals
M = 300 + 65 + 3 * 65        # kg: curb, driver, 3 passengers on average
CRR, CDA, RHO, G = 0.015, 1.4, 1.2, 9.81
ETA_DT = 0.75                # motor + controller efficiency (no regenerative braking)
HOURS_DRIVING = 8.0


def micro_trip():
    v_cr = rng.uniform(15, 25) / 3.6
    a_acc, a_dec = 0.5, 0.8
    t_cr = rng.uniform(20, 120)
    t_stop = rng.uniform(10, 90)
    v = []
    t_a = v_cr / a_acc; t_d = v_cr / a_dec
    v += list(np.arange(0, t_a, 1.0) * a_acc)
    v += [v_cr] * int(t_cr)
    v += list(v_cr - np.arange(0, t_d, 1.0) * a_dec)
    v += [0.0] * int(t_stop)
    return np.clip(np.array(v), 0, None)


def make_cycle(duration_s, stop_scale):
    v = []
    while len(v) < duration_s:
        mt = micro_trip()
        nz = mt[mt > 0]; z = mt[mt == 0]
        v += list(nz) + [0.0] * int(len(z) * stop_scale)
    return np.array(v[:int(duration_s)])


# calibrate stop scaling so that mean speed = 13 km/h on a one-hour cycle
best = None
for s in np.linspace(0.3, 4, 75):
    rng = np.random.default_rng(SEED)
    v = make_cycle(3600, s)
    err = abs(v.mean() - V_AVG_TARGET)
    if best is None or err < best[0]:
        best = (err, s, v)
_, stop_scale, v1h = best
acc = np.diff(v1h, prepend=0.0)
F = M * acc + M * G * CRR * (v1h > 0) + 0.5 * RHO * CDA * v1h ** 2
P_wheel = F * v1h
P_batt_raw = np.where(P_wheel > 0, P_wheel / ETA_DT, 0.0)  # no regeneration
wh_km_raw = P_batt_raw.sum() / 3600 / (v1h.sum() / 1000)
k_cal = WH_PER_KM_TARGET / wh_km_raw
P_batt = P_batt_raw * k_cal
print(f"stop scale {stop_scale:.2f}; mean speed {3.6*v1h.mean():.2f} km/h; raw model {wh_km_raw:.1f} Wh/km -> scale factor {k_cal:.3f}")
pd.DataFrame(dict(t_s=np.arange(len(v1h)), v_kmh=3.6 * v1h, P_batt_W=P_batt)).to_csv(os.path.join(PROC, "rickshaw_cycle_1h.csv"), index=False)

# ---------------- pack ECM simulation for a full day (8 x 1 h of the cycle), see packsim.py
from packsim import simulate_day as _simulate_day


def simulate_day(E_nom_kWh, **kw):
    """Drive 8 h then CC-charge back to soc0."""
    return _simulate_day(np.tile(P_batt, int(HOURS_DRIVING)), E_nom_kWh, **kw)


rows = [simulate_day(E) for E in (4.0, 5.0, 6.0, 8.0, 10.0, 12.0)]
df = pd.DataFrame(rows)
print(df.round(4).to_string())
E_day_kWh = P_batt.sum() / 3600 / 1000 * HOURS_DRIVING
km_day = v1h.sum() / 1000 * HOURS_DRIVING
save_json(dict(stop_scale=stop_scale, mean_speed_kmh=3.6 * v1h.mean(), wh_km_raw=wh_km_raw, energy_scale=k_cal,
               E_day_kWh=E_day_kWh, km_day=km_day, P_peak_W=float(P_batt.max()), P_mean_W=float(P_batt.mean()),
               frac_time_stopped=float(np.mean(v1h == 0)), pack=df.to_dict("records"),
               mass_kg=M, crr=CRR, cda=CDA, eta_dt=ETA_DT), "duty_cycle.json")

# figure: speed and power trace (first 20 min) + pack efficiency/DoD vs size
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
w = slice(0, 1200)
t = np.arange(1200) / 60
ax[0].plot(t, 3.6 * v1h[w], color=C["blue"], lw=0.9, label="Speed (km/h)")
ax0b = ax[0].twinx()
ax0b.plot(t, P_batt[w] / 1000, color=C["orange"], lw=0.7, ls="--", label="Battery power (kW)")
ax[0].set_xlabel("Time (min)"); ax[0].set_ylabel("Speed (km/h)"); ax0b.set_ylabel("Battery power (kW)")
ax0b.spines["right"].set_visible(True); ax0b.grid(False)
ax[0].set_title(f"(a) Synthetic cycle: {3.6*v1h.mean():.1f} km/h mean, {WH_PER_KM_TARGET:.0f} Wh/km")
h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = ax0b.get_legend_handles_labels()
ax[0].legend(h1 + h2, l1 + l2, frameon=False, loc="upper right", fontsize=6.5)
ax[1].plot(df.E_nom, 100 * df.eta_rt, MK[0] if False else "o-", color=C["green"], label="Round-trip efficiency (%)")
ax1b = ax[1].twinx()
ax1b.plot(df.E_nom, 100 * df.dod, "s--", color=C["red"], label="Daily DoD (%)")
ax1b.spines["right"].set_visible(True); ax1b.grid(False)
ax[1].set_xlabel("LFP pack energy (kWh)"); ax[1].set_ylabel("Round-trip efficiency (%)"); ax1b.set_ylabel("Daily DoD (%)")
h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = ax1b.get_legend_handles_labels()
ax[1].legend(h1 + h2, l1 + l2, frameon=False, loc="center right", fontsize=6.5); ax[1].set_title("(b) Pack simulation, one operating day")
fig.tight_layout(); savefig(fig, "fig06_duty_cycle")
