"""Numerical audit: recompute every key number quoted in the manuscript from the stored results and compare.

Each check gives: location in the manuscript, quantity, value as printed, value recomputed from results/*.json
(or from the model code), and a status:
  Correct            - recomputed value rounds to the printed value
  Minor rounding     - differs only in the last printed digit
  Inconsistent       - differs by more than rounding, or the same quantity is printed differently elsewhere
  Incorrect          - printed value is wrong
  Unsupported        - text states something the code does not do (or does without saying)
  Cannot verify      - needs data outside this repository
Run after the pipeline:  python audit_numbers.py   ->  results/audit_numbers.csv and .md
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import os, re, numpy as np, pandas as pd
from common import load_json, RES

fit = load_json("fade_fit.json"); ecm = load_json("ecm_fit.json"); duty = load_json("duty_cycle.json")
sc = load_json("scenarios.json"); unc = load_json("uncertainty.json"); ext = load_json("sadil_validation.json")
sl = load_json("simulink_pack.json"); mc_ = load_json("measured_cycle.json"); ss = load_json("soc_shape_check.json")
pb = load_json("pybamm_sei.json"); gmp = load_json("gmp_audit.json"); r0 = load_json("r0_check.json")
S = {s["scenario"].split()[0]: s for s in sc["scenarios"]}
mc = unc["mc"]; me, sy = mc_["measured"], mc_["synthetic"]; ag = mc_["ageing"]
pv = {p["profile"]: p for p in fit["profiles"]}
p5 = [p for p in duty["pack"] if p["E_nom"] == 5.0][0]
sl5 = [p for p in sl["pack"] if p["E_nom"] == 5][0]
st = sc["station_profiles"]

rows = []


def chk(loc, qty, printed, value, nd, note=""):
    """printed: number as printed in the paper; value: recomputed; nd: decimals printed."""
    v = round(value, nd); p = float(printed)
    if abs(v - p) < 1e-9:
        status = "Correct"
    elif abs(v - p) <= 10 ** (-nd) + 1e-9:
        status = "Minor rounding"
    else:
        status = "Inconsistent"
    rows.append(dict(location=loc, quantity=qty, reported=printed, recalculated=f"{value:.{nd + 2}f}",
                     difference=f"{p - value:+.{nd + 2}f}", status=status, correction=note))


def manual(loc, qty, printed, value, status, note):
    rows.append(dict(location=loc, quantity=qty, reported=printed, recalculated=value, difference="", status=status, correction=note))


# ---------------------------------------------------------------- fade model
chk("Abstract; Sec. 3.2; Table 6", "Calendar LOTPO-CV mean RMSE (pp)", "1.17", 100 * fit["cv_cal_rmse_mean"], 2)
chk("Abstract; Sec. 3.2; Table 6", "Cycle LOTPO-CV mean RMSE (pp)", "1.37", 100 * fit["cv_cyc_rmse_mean"], 2)
chk("Abstract; Table 6", "Power-law baseline CV RMSE (pp)", "1.92", 100 * fit["bl_pow_rmse_mean"], 2)
chk("Abstract; Table 6", "Linear baseline CV RMSE (pp)", "3.47", 100 * fit["bl_lin_rmse_mean"], 2)
chk("Sec. 3.2", "Error reduction vs power law (%)", "29", 100 * (1 - fit["cv_cyc_rmse_mean"] / fit["bl_pow_rmse_mean"]), 0)
chk("Sec. 3.2", "Error reduction vs linear law (%)", "61", 100 * (1 - fit["cv_cyc_rmse_mean"] / fit["bl_lin_rmse_mean"]), 0)
chk("Abstract; Table 6", "Held-out PV profile RMSE (pp)", "0.86", 100 * pv["PV"]["rmse_model_mid"], 2)
chk("Abstract; Table 6", "Held-out PV+PRL profile RMSE (pp)", "1.16", 100 * pv["PV+PRL"]["rmse_model_mid"], 2)
chk("Sec. 3.2", "Calendar share of loss, PV (%)", "71", 100 * pv["PV"]["calendar_share_end"], 0)
chk("Sec. 3.2", "Calendar share of loss, PV+PRL (%)", "91", 100 * pv["PV+PRL"]["calendar_share_end"], 0)
chk("Sec. 3.2; Table 6", "Calendar fit RMSE (pp)", "0.94", 100 * fit["rmse_cal_fit"], 2)
chk("Sec. 3.2; Table 6", "Calendar fit R2", "0.959", fit["r2_cal"], 3)
chk("Sec. 3.2; Table 6", "Cycle fit RMSE (pp)", "1.61", 100 * fit["rmse_cyc_fit"], 2)
chk("Sec. 3.2; Table 6", "Cycle fit R2", "0.950", fit["r2_cyc"], 3)
chk("Sec. 2.2", "Usable bootstrap resamples", "351", fit["n_boot"], 0)
chk("Table 5", "E_a,c (kJ/mol)", "28.4", fit["p_cal"][1] / 1000, 1)
chk("Table 5", "z_c", "0.482", fit["p_cal"][4], 3)
chk("Table 5", "s1", "2.37", fit["p_cal"][2], 2)
chk("Table 5", "s2", "0.70", fit["p_cal"][3], 2)
chk("Table 5", "ln b0", "-8.33", fit["p_cyc"][0], 2)
chk("Table 5", "E_a,y (kJ/mol)", "2.5", fit["p_cyc"][1] / 1000, 1)
chk("Table 5", "b1", "-0.08", fit["p_cyc"][2], 2)
chk("Table 5", "b2", "0.35", fit["p_cyc"][3], 2)
chk("Table 5", "z_y", "0.713", fit["p_cyc"][4], 3)
chk("Table 5", "z_c bootstrap lower", "0.437", fit["boot_lo"][4], 3)
chk("Table 5", "z_c bootstrap upper", "0.564", fit["boot_hi"][4], 3)
cvc = pd.DataFrame(fit["cv_cal"]); inner = cvc[(cvc.T_C <= 40) & ~((cvc.T_C == 25) & (cvc.SOC == 1.0))]
manual("Sec. 3.2", "Calendar CV: all 0-40 degC TPs <= 1.0 pp except 25 degC/100 % SOC", "<= 1.0 pp",
       f"max {100 * inner.rmse.max():.2f} pp ({inner.loc[inner.rmse.idxmax(), 'tp']})",
       "Correct" if inner.rmse.max() <= 0.0105 else "Inconsistent",
       "" if inner.rmse.max() <= 0.0105 else "State the true maximum")
cvy = pd.DataFrame(fit["cv_cyc"])
chk("Sec. 3.2", "Cycle CV: TPs within 1.2 pp (count of 10)", "8", float((cvy.rmse <= 0.0125).sum()), 0)
chk("Sec. 3.2; Table 6", "Cycle CV, 40 % DoD TP RMSE (pp)", "6.3", 100 * cvy.rmse.max(), 1)
# ---------------------------------------------------------------- external test
r = ext["ratio_meas_pred"]
chk("Abstract; Sec. 3.3", "External 25 degC ratio, lowest", "1.48", min(r[:4]), 2)
chk("Abstract; Sec. 3.3", "External 25 degC ratio, highest", "1.71", max(r[:4]), 2)
chk("Sec. 3.3", "Single in-domain multiplier", "1.61", ext["implied_multiplier_in_domain"], 2)
chk("Table 6", "External in-domain RMSE, model (pp)", "0.60", 100 * ext["in_domain_rmse_model"], 2)
# ---------------------------------------------------------------- physics check
zr = [x["z_30_365d"] for x in pb["runs"] if x["SOC"] >= 0.5]
chk("Sec. 3.3; Table 6", "PyBaMM time exponent, low end", "0.55", min(zr), 2)
chk("Sec. 3.3; Table 6", "PyBaMM time exponent, high end", "0.60", max(zr), 2)
run = {(x["T_C"], x["SOC"]): x for x in pb["runs"]}
chk("Sec. 3.3", "PyBaMM loss at 10 % SOC relative to 50 % (%)", "3", 100 * run[(25, 0.1)]["LLI_1y"] / run[(25, 0.5)]["LLI_1y"], 0)
chk("Sec. 3.3", "PyBaMM loss at 98 % SOC relative to 50 %", "1.04", run[(25, 0.98)]["LLI_1y"] / run[(25, 0.5)]["LLI_1y"], 2)
chk("Sec. 3.3", "Scheduled-charging gain, SEI SOC shape, nominal (%)", "12", 100 * ss["cases"]["nominal"]["sei_shape"]["gain"], 0)
chk("Sec. 3.3", "Scheduled-charging gain, SEI SOC shape, field (%)", "14", 100 * ss["cases"]["field"]["sei_shape"]["gain"], 0)
# ---------------------------------------------------------------- circuit model and Simulink
res = ecm["results"]
chk("Abstract; Sec. 3.4", "1RC US06 RMSE 25 degC (mV)", "10.7", res["T25_RC1"]["rmse_US06_mV"], 1)
chk("Abstract; Sec. 3.4", "1RC FUDS RMSE 25 degC (mV)", "12.7", res["T25_RC1"]["rmse_FUDS_mV"], 1)
chk("Sec. 3.4", "R0 (ohm)", "0.164", res["T25_RC1"]["params"][0], 3)
chk("Sec. 3.4", "R1 (ohm)", "0.068", res["T25_RC1"]["params"][1], 3)
chk("Sec. 3.4", "tau1 (s)", "123", res["T25_RC1"]["params"][2], 0)
chk("Sec. 3.4", "Step-estimate R0 (ohm)", "0.157", r0["R_step_median_ohm"], 3)
chk("Sec. 3.4", "Pack round-trip efficiency, 5 kWh (%)", "97.6", 100 * p5["eta_rt"], 1)
chk("Sec. 3.4", "Daily DoD, 5 kWh (%)", "69", 100 * p5["dod"], 0)
chk("Sec. 3.4", "Peak C-rate, 5 kWh", "0.52", p5["Cmax"], 2)
chk("Sec. 3.4", "Mean discharge rate, 5 kWh (C)", "0.089", p5["Cavg_dis"], 3, "Print 0.088 (0.0885)")
chk("Sec. 3.4", "0.2C recharge time (h)", "3.6", p5["t_charge_h"], 1)
chk("Sec. 3.4", "Temperature rise, Python (K)", "3.6", p5["dT_max"], 1)
chk("Sec. 3.4", "Temperature rise, Simulink (K)", "3.5", sl5["dT_max"], 1)
d = sl["diff_vs_python"]
chk("Abstract; Sec. 3.4", "Largest Simulink-Python difference (%)", "1.4", 100 * max(v["max_rel_diff"] for v in d.values()), 1)
chk("Sec. 3.4", "Charge-time difference (%)", "1.0", 100 * d["t_charge_h"]["max_rel_diff"], 1)
chk("Sec. 3.4", "Efficiency/DoD/Vmin/Cmax difference bound (%)", "0.02",
    100 * max(d[k]["max_rel_diff"] for k in ("eta_rt", "dod", "vmin_cell", "Cmax")), 2)
chk("Sec. 3.4", "Minimum pack voltage (V)", "51.1", 16 * sl5["vmin_cell"], 1)
# ---------------------------------------------------------------- duty cycle and measured log
chk("Sec. 2.4", "Road-load specific energy (Wh/km)", "45.5", duty["wh_km_raw"], 1)
chk("Sec. 2.4", "Energy scale factor", "0.747", duty["energy_scale"], 3)
chk("Sec. 2.4", "Daily distance (km)", "104", duty["km_day"], 0)
chk("Sec. 2.4", "Daily energy (kWh)", "3.54", duty["E_day_kWh"], 2)
chk("Sec. 2.4", "Mean power (W)", "442", duty["P_mean_W"], 0)
chk("Sec. 2.4", "Peak power (kW)", "2.58", duty["P_peak_W"] / 1000, 2)
chk("Abstract; Sec. 3.4", "Measured mean power above synthetic (%)", "14", 100 * (me["P_mean_W"] / sy["P_mean_W"] - 1), 0)
chk("Sec. 3.4", "Measured mean current (A)", "10.5", me["I_mean"], 1)
chk("Sec. 3.4", "Measured charge (Ah)", "12.6", me["Ah"], 1)
chk("Sec. 3.4", "Measured motor-off share (%)", "21", 100 * me["frac_motor_off"], 0)
chk("Sec. 3.4", "Synthetic zero-power share (%)", "29", 100 * sy["frac_zero"], 0)
chk("Sec. 3.4", "Measured daily energy (kWh)", "4.04", me["E_day_kWh"], 2)
ms, sy_ = ag["measured_scaled"], ag["synthetic"]
chk("Sec. 3.4", "LFP life, demand-sized packs (y)", "10.4", ms["S2"]["life_y"], 1)
chk("Sec. 3.4", "LFP/lead-acid LCOS ratio, measured", "0.26", ms["lfp_over_la_lcos"], 2)
chk("Sec. 3.4", "Scheduled-charging gain, measured (%)", "19", 100 * ms["sched_gain"], 0)
dl = max(abs(ms[k]["lcos"] / sy_[k]["lcos"] - 1) for k in ("S1", "S2", "S2s", "S2f"))
dlife = max(abs(ms[k]["life_y"] / sy_[k]["life_y"] - 1) for k in ("S1", "S2", "S2s", "S2f"))
dcpk = max(abs(ms[k]["cost_per_km"] / sy_[k]["cost_per_km"] - 1) for k in ("S1", "S2", "S2s", "S2f"))
manual("Abstract; Conclusion 6", "'battery lives and costs change by less than 1 %'", "< 1 %",
       f"life {100 * dlife:.1f} %, LCOS {100 * dl:.1f} %, cost per km {100 * dcpk:.0f} %", "Inconsistent",
       "True for life (<1.1 %) and LCOS; cost per km rises ~14 % because distance is held fixed. Say 'lives and levelised costs' and 'about 1 %'.")
# ---------------------------------------------------------------- deterministic scenarios
chk("Sec. 3.5; Table 7", "S1 life (y)", "0.46", S["S1"]["first_life_y"], 2)
chk("Sec. 3.5", "S1 life (months)", "5.5", 12 * S["S1"]["first_life_y"], 1)
chk("Sec. 3.5", "S1 DoD when new (%)", "89", 100 * 3.54 / (0.92 * 0.9 * 4.8), 0)
chk("Sec. 3.5; Table 7", "S1 LCOS", "108.5", S["S1"]["lcos"], 1)
chk("Table 7", "S1 cost per km", "3.69", S["S1"]["cost_per_km"], 2)
chk("Sec. 3.5; Table 7", "S1b LCOS", "71.3", S["S1b"]["lcos"], 1)
chk("Table 7", "S1b cost per km", "2.43", S["S1b"]["cost_per_km"], 2)
chk("Sec. 3.5; Table 7", "S1b life (y)", "0.87", S["S1b"]["first_life_y"], 2)
chk("Sec. 3.5; Table 7", "S2 life (y)", "10.3", S["S2"]["first_life_y"], 1)
chk("Sec. 3.5; Table 7", "S2 LCOS", "28.2", S["S2"]["lcos"], 1)
chk("Sec. 3.5; Table 7", "S2' life (y)", "12.2", S["S2'"]["first_life_y"], 1)
chk("Sec. 3.5; Table 7", "S2' LCOS", "27.8", S["S2'"]["lcos"], 1)
chk("Table 7", "S3 life (y)", "12.3", S["S3"]["first_life_y"], 1, "12.25 printed as 12.3 (round half up); acceptable")
chk("Table 7", "S3 LCOS", "27.5", S["S3"]["lcos"], 1)
chk("Sec. 3.5", "Field multiplier", "1.76", sc["m_field"], 2)
chk("Sec. 3.5; Table 7", "S2-f life (y)", "3.6", S["S2-f"]["first_life_y"], 1)
chk("Sec. 3.5; Table 7", "S2-f LCOS", "43.8", S["S2-f"]["lcos"], 1)
chk("Sec. 3.5; Table 7", "S3-f life (y)", "4.4", S["S3-f"]["first_life_y"], 1)
chk("Sec. 3.5; Table 7", "S3-f LCOS", "39.7", S["S3-f"]["lcos"], 1)
chk("Sec. 3.6", "Scheduled-charging LCOS gain, nominal (%)", "1.5",
    100 * (1 - sc["opt"]["nominal_1"]["lcos"] / sc["opt"]["nominal_0"]["lcos"]), 1)
chk("Sec. 3.6", "Scheduled-charging LCOS gain, field (%)", "7.7",
    100 * (1 - sc["opt"]["field_1"]["lcos"] / sc["opt"]["field_0"]["lcos"]), 1)
chk("Sec. 3.6", "Fine-grid LCOS improvement (%)", "1", 100 * sc["fine"]["nominal_1"]["rel_diff"], 0)
chk("Abstract; Sec. 3.6", "Station peak, uncontrolled LFP (kW)", "57", max(st["LFP_uncontrolled"]), 0)
chk("Abstract; Sec. 3.6", "Station peak, scheduled LFP (kW)", "25", max(st["LFP_scheduled"]), 0)
chk("Sec. 3.6", "Station peak, lead-acid (kW)", "28", max(st["LA_uncontrolled"]), 0)
la_ev = sum(st["LA_uncontrolled"][17:23]) / sum(st["LA_uncontrolled"])
chk("Sec. 3.6", "Lead-acid energy in 17-23 h peak (%)", "55", 100 * la_ev, 0)
chk("Sec. 3.6", "Daily station energy, LFP (kWh)", "202", sum(st["LFP_scheduled"]), 0)
chk("Sec. 3.6", "Daily station energy, lead-acid (kWh)", "252", sum(st["LA_uncontrolled"]), 0)
manual("Highlights; Conclusion 4", "'halves station peak load'", "halves", f"{100 * (1 - max(st['LFP_scheduled']) / max(st['LFP_uncontrolled'])):.0f} % reduction",
       "Correct", "57 to 25 kW is a 56 % cut; 'more than halves' is more exact")
# ---------------------------------------------------------------- Monte Carlo and Sobol
chk("Abstract; Table 8", "Lead-acid life median (y)", "0.75", mc["life_la"]["median"], 2)
chk("Abstract; Table 8", "Lead-acid life 2.5 %", "0.33", mc["life_la"]["lo95"], 2)
chk("Abstract; Table 8", "Lead-acid life 97.5 %", "1.35", mc["life_la"]["hi95"], 2)
chk("Abstract; Table 8", "LFP life (scheduled) median (y)", "4.3", mc["life_lfp_sched"]["median"], 1)
chk("Abstract; Table 8", "LFP life (scheduled) 2.5 %", "2.2", mc["life_lfp_sched"]["lo95"], 1)
chk("Abstract; Table 8", "LFP life (scheduled) 97.5 %", "10.9", mc["life_lfp_sched"]["hi95"], 1)
chk("Table 8", "LFP life (uncontrolled) median (y)", "3.4", mc["life_lfp_unc"]["median"], 1)
chk("Table 8", "LFP life nominal cells (y)", "11.5", mc["life_lfp_sched_nominal"]["median"], 1)
chk("Abstract; Table 8", "Lead-acid LCOS median", "67.9", mc["lcos_la"]["median"], 1)
chk("Abstract; Table 8", "LFP LCOS median", "42.9", mc["lcos_lfp_sched"]["median"], 1)
chk("Table 8", "LCOS ratio median", "1.62", mc["ratio_la_over_lfp"]["median"], 2)
chk("Abstract; Table 8", "P(LFP cheaper)", "0.88", mc["p_lfp_cheaper"], 2)
chk("Abstract; Table 8", "Scheduled life gain median (%)", "23", 100 * mc["life_gain_sched"]["median"], 0)
chk("Abstract; Table 8", "Scheduled life gain 2.5 % (%)", "11", 100 * mc["life_gain_sched"]["lo95"], 0)
chk("Abstract; Table 8", "Scheduled life gain 97.5 % (%)", "45", 100 * mc["life_gain_sched"]["hi95"], 0)
chk("Table 8", "Cost per km LA median", "2.73", mc["cpk_la"]["median"], 2)
chk("Table 8", "Cost per km LFP median", "1.69", mc["cpk_lfp_sched"]["median"], 2)
manual("Sec. 2.8", "Sobol sample count", "30720", f"{unc['n_sobol']:.0f}", "Incorrect",
       "calc_second_order=False gives N(D+2) = 1024 x 16 = 16,384 model runs; print 16,384")
sob = {k: {r_["index"]: r_ for r_ in v} for k, v in unc["sobol"].items()}
for nm, pr in (("N100", "0.71"), ("price_la", "0.13"), ("cell_mult", "0.09"), ("T2_la", "0.04"), ("price_lfp", "0.035"), ("scrap_la", "0.025")):
    nd = len(pr.split(".")[1])
    chk("Sec. 3.7", f"S_T(LCOS gap) {nm}", pr, sob["DIFF"][nm]["ST"], nd)
chk("Sec. 3.7", "S_T(LFP LCOS) cell quality", "0.71", sob["LCOS_LFP"]["cell_mult"]["ST"], 2)
chk("Sec. 3.7", "S_T(LFP LCOS) LFP price", "0.27", sob["LCOS_LFP"]["price_lfp"]["ST"], 2)
chk("Sec. 3.7", "S_T(LA LCOS) N100", "0.80", sob["LCOS_LA"]["N100"]["ST"], 2)
chk("Sec. 3.7", "S_T(LA LCOS) lead-acid price", "0.15", sob["LCOS_LA"]["price_la"]["ST"], 2)
manual("Abstract", "'LFP packs 4.3 years (2.2-10.9)'", "LFP", "value is for scheduled charging", "Inconsistent",
       "Add 'with scheduled charging' (uncontrolled: 3.4 y, 1.6-9.1)")
manual("Conclusion 3", "'LFP packs about 2.2-10.9 years'", "2.2-10.9", "scheduled-charging interval", "Inconsistent",
       "State charging strategy; uncontrolled interval is 1.6-9.1 y")
# ---------------------------------------------------------------- GMP audit
chk("Sec. 3.1; Table 4", "corr(cell sum, pack V)", "-0.003", gmp["corr_cellsum_packV"], 3)
chk("Sec. 3.1; Table 4", "KS p (current)", "0.35", gmp["current_ks_uniform_p"], 2)
chk("Sec. 3.1; Table 4", "Shapiro p (temperature)", "0.60", gmp["temperature_shapiro_p"], 2)
chk("Sec. 3.1", "Quadratic RMSE (mAh)", "56", 1000 * gmp["quadratic_fit_rmse_Ah"], 0)
# ---------------------------------------------------------------- model description vs code
manual("Sec. 2.3, Eq. (4)", "ECM sign convention", "I > 0 on charge", "pack model and Simulink use I > 0 on discharge",
       "Inconsistent", "State both conventions; give the discharge-positive form used in the pack model")
manual("Sec. 2.5", "LFP battery temperature rise in ageing loop", "'rise from the thermal model'",
       "dT = 4.3 (4/E)^0.7 K, a fit to the step-4 thermal results", "Unsupported", "Give the formula in the text")
manual("Sec. 2.5/2.7", "LFP round-trip efficiency", "0.975 'from the circuit model'", "ECM gives 0.974-0.982 by pack size; 0.975 used for all sizes",
       "Minor rounding", "Say that one value is used for all sizes")
manual("Sec. 2.5", "Energy drawn from OCV source", "not stated", "E_req = E_day/0.985 (1.5 % discharge loss) sets DoD", "Unsupported", "Document")
manual("Sec. 2.6", "Lead-acid temperature", "not stated", "mean ambient during driving hours + 2 K", "Unsupported", "Document")
manual("Sec. 2.6", "Lead-acid Miner rule with k = 1", "DoD-dependent cycle life", "N(DoD)*DoD = N100: identical to a constant Ah-throughput model",
       "Correct", "State this equivalence; DoD only matters when k differs from 1")
# ---------------------------------------------------------------- items recomputed from the raw TUM files
from tum_data import load_calendar, load_cycle
_cal = load_calendar(); _cyc = load_cycle()
_end = _cyc.groupby("key").t_h.max()
_others = _end.drop("25C_50SOC_100DOD_1C1C")
manual("Sec. 2.2", "Elapsed time of every cycle test 20,500-21,200 h", "20,500-21,200 h (every test)",
       f"{_others.min():.0f}-{_others.max():.0f} h for 15 tests; 25 degC/100 % DoD test ends at {_end['25C_50SOC_100DOD_1C1C']:.0f} h",
       "Incorrect", "Say 'for 15 of the 16 tests; the 25 degC/100 % DoD test ended at about 9,900 h'")
_g = _cal[_cal.T_C == 40].sort_values("t_h").groupby("SOC").q_rel.last().mul(-1).add(1).mul(100)
chk("Sec. 3.2", "40 degC/100 % SOC loss after 29 months (%)", "13.6", _g.loc[1.0], 1)
chk("Sec. 3.2", "40 degC/0 % SOC loss after 29 months (%)", "3.5", _g.loc[0.0], 1)
manual("Sec. 2.4; Table 2", "Specific energy 34 Wh/km attributed to [lairenlakpam2017]", "34 (measured value of ref.)",
       "abstract of ref. reports 31.17 Wh/km on its drive cycle", "Incorrect",
       "Keep 34 as base (an assumption 9 % above 31.17, below the measured-log demand) and cite 31.17 correctly")
manual("Introduction", "Hasan: lead-acid about four years at 60 % DoD; >1 million rickshaws; 1700 cycles at 60 % DoD", "",
       "full text not accessible in this revision (abstract does not state these numbers)", "Cannot verify",
       "Author must check against the full text of [hasan2020] before submission")

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "audit_numbers.csv"), index=False)
with open(os.path.join(RES, "audit_numbers.md"), "w", encoding="utf-8") as f:
    f.write("| Location | Quantity | Reported | Recalculated | Difference | Status | Required correction |\n|---|---|---|---|---|---|---|\n")
    for r_ in rows:
        f.write("| " + " | ".join(str(r_[k]).replace("|", "/") for k in ("location", "quantity", "reported", "recalculated", "difference", "status", "correction")) + " |\n")
print(df.status.value_counts().to_string())
print(df[df.status != "Correct"][["location", "quantity", "reported", "recalculated", "status"]].to_string())
