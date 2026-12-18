"""Step 18: duty-profile comparison figure and decision scenarios (eighth review).

(a) Measured vs synthetic battery current (both at 48 V): histogram, mean, RMS, maximum, variability, rest periods,
    equivalent full cycles per day for a 5.12 kWh pack, and discharge pattern. This checks operating-profile
    assumptions only; it says nothing about degradation or lifetime.
(b) Optimistic / base / conservative decision scenarios: LFP life, break-even flooded-set life and the ratio of the two,
    deterministic at base inputs otherwise.

Outputs: results/duty_scenarios.json, paper/figs/fig06d_duty_comparison.{pdf,png}
"""
import os, sys
import numpy as np, pandas as pd
from common import save_json, ROOT, PROC, savefig, plt, C
from lifesim import sim_lfp, sim_la, BASE, E_LFP_STD, E_LA_STD

sys.stdout.reconfigure(encoding="utf-8")
V, I_OFF, HOURS = 48.0, 0.85, 8.0
Im = pd.read_csv(os.path.join(ROOT, "data", "own_rickshaw", "normal_operation_current_1hz.csv")).current_A.values
Ps = np.clip(pd.read_csv(os.path.join(PROC, "rickshaw_cycle_1h.csv")).P_batt_W.values, 0, None)
Is = Ps / V


def runs(mask):
    e = np.diff(np.r_[0, mask.astype(int), 0])
    return np.where(e == -1)[0] - np.where(e == 1)[0]


def stats(I):
    off = I <= I_OFF
    r = runs(off)
    E_day = V * I.mean() * HOURS / 1000
    return dict(I_mean=float(I.mean()), I_rms=float(np.sqrt((I ** 2).mean())), I_max=float(I.max()),
                I_p95=float(np.percentile(I, 95)), cv=float(I.std() / I.mean()), frac_off=float(off.mean()),
                rest_median_s=float(np.median(r)) if r.size else 0.0, rest_per_h=float(r.size / (I.size / 3600)),
                drive_median_s=float(np.median(runs(~off))), E_day_kWh=E_day, fec_day_512=E_day / E_LFP_STD,
                rms_over_mean=float(np.sqrt((I ** 2).mean()) / I.mean()))


sm, ss = stats(Im), stats(Is)
out = dict(measured=sm, synthetic=ss,
           note="Synthetic current = synthetic battery power / 48 V. Checks the operating profile only, not degradation or life.")
print(pd.DataFrame(dict(measured=sm, synthetic=ss)).round(3))

# ---- figure
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
t = np.arange(1200) / 60
ax[0].plot(t, Im[:1200], lw=0.8, color=C["blue"], label="Measured")
ax[0].plot(t, Is[:1200], lw=0.8, color=C["orange"], alpha=0.8, label="Synthetic (48 V)")
ax[0].set_xlabel("Time (min)"); ax[0].set_ylabel("Battery current (A)"); ax[0].set_title("(a) First 20 min", loc="left")
ax[0].legend(frameon=False, fontsize=8)
bins = np.arange(0, 56, 2)
ax[1].hist(Im, bins=bins, density=True, alpha=0.6, color=C["blue"], label="Measured")
ax[1].hist(Is, bins=bins, density=True, histtype="step", lw=1.5, color=C["orange"], label="Synthetic")
for s, c in ((sm, C["blue"]), (ss, C["orange"])):
    ax[1].axvline(s["I_mean"], color=c, ls=":", lw=1)
ax[1].set_xlabel("Battery current (A)"); ax[1].set_ylabel("Share of time (A$^{-1}$)"); ax[1].set_title("(b) Current histogram", loc="left")
ax[1].legend(frameon=False, fontsize=8)
for I, c, lab in ((Im, C["blue"], "Measured"), (Is, C["orange"], "Synthetic")):
    x = np.sort(I)[::-1]; e = np.cumsum(x) / x.sum()
    ax[2].plot(x, e, color=c, label=lab)
ax[2].invert_xaxis()
ax[2].set_xlabel("Battery current (A)"); ax[2].set_ylabel("Share of charge delivered above current")
ax[2].set_title("(c) Charge by current level", loc="left"); ax[2].legend(frameon=False, fontsize=8)
fig.tight_layout()
savefig(fig, "fig06d_duty_comparison")

# ---- (b) decision scenarios
NF = np.geomspace(25, 40000, 1500)


def be(lfp_kw, la_kw):
    tgt = sim_lfp(E_LFP_STD, 0.9, 1, **lfp_kw)["lcos"][0]
    o = sim_la(np.full(NF.size, E_LA_STD), N100=NF, **la_kw)
    ok = o["lcos"] <= tgt; i = int(np.argmax(ok))
    return float(12 * o["first_life"][i]) if ok.any() and o["first_life"][i] < 15 else float("nan")


SCEN = [
    ("Optimistic", "LFP Tk 16,000/kWh; cells like the 280 Ah test cell (x1.19); scrap Tk 80/kg; discount 12%",
     dict(price_lfp=16000.0, f_cal=1.19, f_cyc=1.19), dict(scrap_la=2080.0)),
    ("Base", "LFP Tk 20,000/kWh; cells at the data-based median (x1.30; forklift cells 1.30-1.41); scrap Tk 80/kg; discount 12%",
     dict(f_cal=1.30, f_cyc=1.30), dict()),
    ("Survey-anchored", "LFP Tk 20,000/kWh; survey-anchored cells (x1.76); scrap Tk 80/kg; discount 12%",
     dict(f_cal=1.76, f_cyc=1.76), dict()),
    ("Conservative", "LFP Tk 23,000/kWh; cells like the e-rickshaw test cells (x2.75); scrap Tk 160/kg; discount 25%",
     dict(price_lfp=23000.0, f_cal=2.75, f_cyc=2.75, r=0.25), dict(scrap_la=4160.0, r=0.25)),
]
rows = []
for lab, desc, lk, ak in SCEN:
    lfp = sim_lfp(E_LFP_STD, 0.9, 1, **lk)
    b = be(lk, ak)
    life = float(lfp["first_life"][0])
    rows.append(dict(scenario=lab, inputs=desc, lfp_life_y=life, be_flooded_mo=b, ratio=12 * life / b,
                     lfp_cheaper_vs_12mo=bool(b > 12), lfp_cheaper_vs_18mo=bool(b > 18)))
out["scenarios"] = rows
print(pd.DataFrame(rows).drop(columns="inputs").round(2))
save_json(out, "duty_scenarios.json")
