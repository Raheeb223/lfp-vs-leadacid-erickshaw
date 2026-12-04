"""Step 1: data audit of the GMP Lithium LiFePO4 pack dataset (Mendeley k675pxrd83 v2).

Tests whether the cycle-level records carry the stress information needed to
calibrate or validate a degradation model (DoD, temperature, current).
"""
import os
import numpy as np, pandas as pd, scipy.stats as st
from common import RAW, PROC, savefig, save_json, C, plt

f = os.path.join(RAW, "gmp", "GMP_LFP_40Ah_3000Cycle.csv")
d = pd.read_csv(f)
n = len(d)
cap = d["Capacity(Ah)"].values
cyc = d["CycleNumber"].values
I = d["Current(A)"]
T = d["Temperature(C)"]
cells = d[[f"Cell{i}_V" for i in range(1, 9)]]
dq = np.diff(cap)

res = {}
res["n_records"] = n
res["missing_values"] = int(d.isna().sum().sum())
res["dod_equals_cycle_over_30_maxabs"] = float(np.max(np.abs(d["DoD(%)"] - cyc / 30)))
res["capacity_first"] = float(cap[0]); res["capacity_last"] = float(cap[-1])
res["frac_cycles_capacity_increase"] = float(np.mean(dq > 0))
res["soh_equals_cap_over_40_maxabs"] = float(np.max(np.abs(d["SOH(%)"] - cap / 40 * 100)))
res["rul_equals_3000_minus_cycle"] = bool(np.all(d["RUL(cycles)"] == 3000 - cyc))
ks = st.kstest((I + 40) / 80, "uniform")
res["current_ks_uniform_stat"] = float(ks.statistic); res["current_ks_uniform_p"] = float(ks.pvalue)
sh = st.shapiro(T)
res["temperature_shapiro_W"] = float(sh.statistic); res["temperature_shapiro_p"] = float(sh.pvalue)
res["temperature_mean"] = float(T.mean()); res["temperature_sd"] = float(T.std())
res["lag1_autocorr_temperature"] = float(T.autocorr(1))
res["lag1_autocorr_current"] = float(I.autocorr(1))
res["lag1_autocorr_capacity_increment"] = float(pd.Series(dq).autocorr(1))
res["corr_cellsum_packV"] = float(np.corrcoef(cells.sum(1), d["Voltage(V)"])[0, 1])
res["corr_dq_temperature"] = float(np.corrcoef(T[1:], dq)[0, 1])
res["corr_dq_abs_current"] = float(np.corrcoef(I.abs()[1:], dq)[0, 1])
r_t = st.pearsonr(T[1:], dq); r_i = st.pearsonr(I.abs()[1:], dq)
res["p_dq_temperature"] = float(r_t.pvalue); res["p_dq_abs_current"] = float(r_i.pvalue)
p2 = np.polyfit(cyc, 40 - cap, 2)
res["quadratic_fit_coeffs"] = p2.tolist()
res["quadratic_fit_rmse_Ah"] = float(np.sqrt(np.mean((np.polyval(p2, cyc) - (40 - cap)) ** 2)))
res["cell_voltage_sd_mV"] = float(cells.values.std() * 1000)
save_json(res, "gmp_audit.json")
d.to_csv(os.path.join(PROC, "gmp_checked_copy.csv"), index=False)  # unchanged values, processed copy
for k, v in res.items():
    print(f"{k:40s} {v}")

# Figure: four diagnostic panels
fig, ax = plt.subplots(2, 2, figsize=(7.0, 4.8))
a = ax[0, 0]
a.plot(cyc, cap, color=C["blue"], label="Capacity (dataset)")
a.plot(cyc, 40 - np.polyval(p2, cyc), color=C["red"], ls="--", lw=1, label=f"Quadratic in cycle number\n(RMSE {res['quadratic_fit_rmse_Ah']*1000:.0f} mAh)")
a.set_xlabel("Cycle number"); a.set_ylabel("Capacity (Ah)"); a.legend(frameon=False); a.set_title("(a) Capacity record")
a = ax[0, 1]
a.plot(cyc, d["DoD(%)"], color=C["orange"], label="DoD(%) column")
a.plot(cyc, cyc / 30, color=C["black"], ls=":", label="Cycle number / 30")
a.set_xlabel("Cycle number"); a.set_ylabel("DoD (%)"); a.legend(frameon=False); a.set_title("(b) DoD column equals cycle/30")
a = ax[1, 0]
a.hist(I, bins=40, color=C["sky"], edgecolor="white", density=True, label="Current(A)")
a.axhline(1 / 80, color=C["black"], ls="--", lw=1, label=f"Uniform(-40, 40)\nKS p = {res['current_ks_uniform_p']:.2f}")
a.set_xlabel("Pack current (A)"); a.set_ylabel("Density"); a.legend(frameon=False, loc="lower center"); a.set_title("(c) Current distribution")
a = ax[1, 1]
a.scatter(cells.sum(1), d["Voltage(V)"], s=2, color=C["green"], alpha=0.5)
a.set_xlabel("Sum of eight cell voltages (V)"); a.set_ylabel("Pack voltage (V)")
a.xaxis.set_major_locator(plt.MaxNLocator(4))
a.set_title(f"(d) Cell sum vs pack voltage, r = {res['corr_cellsum_packV']:.3f}")
fig.tight_layout()
savefig(fig, "fig02_gmp_audit")
