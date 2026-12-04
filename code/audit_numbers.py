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
chk("Sec. 4.1; Table 6", "Held-out PV profile RMSE (pp)", "0.86", 100 * pv["PV"]["rmse_model_mid"], 2)
chk("Sec. 4.1; Table 6", "Held-out PV+PRL profile RMSE (pp)", "1.16", 100 * pv["PV+PRL"]["rmse_model_mid"], 2)
chk("Sec. 4.1; Table 6", "Held-out PV profile, power-law RMSE (pp)", "1.45", 100 * pv["PV"]["rmse_pow"], 2)
chk("Sec. 4.1; Table 6", "Held-out PV+PRL profile, power-law RMSE (pp)", "2.72", 100 * pv["PV+PRL"]["rmse_pow"], 2)
chk("Sec. 4.1; Table 6", "PV profile: share of check-ups inside band (%)", "68", 100 * pv["PV"]["frac_inside_band"], 0)
chk("Sec. 4.1; Table 6", "PV+PRL profile: share of check-ups inside band (%)", "18", 100 * pv["PV+PRL"]["frac_inside_band"], 0)
chk("Sec. 4.1", "PV end over-prediction (pp)", "1.3", -100 * pv["PV"]["end_err_mid"], 1)
chk("Sec. 4.1", "PV+PRL end over-prediction (pp)", "1.5", -100 * pv["PV+PRL"]["end_err_mid"], 1)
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
chk("Table 6", "External in-domain RMSE, power law (pp)", "0.54", 100 * ext["in_domain_rmse_pow"], 2)
bath = load_json("bath280_validation.json")
chk("Abstract; Sec. 4.2", "280 Ah measured/predicted at end", "1.19", bath["multiplier_end"], 2)
chk("Sec. 4.2", "280 Ah measured loss (%)", "7.07", 100 * bath["loss_meas_end"], 2)
chk("Sec. 4.2", "280 Ah predicted loss (%)", "5.96", 100 * bath["loss_pred_end"], 2)
chk("Sec. 4.2; Table 6", "280 Ah RMSE, model (pp)", "0.98", 100 * bath["rmse_model"], 2)
chk("Sec. 4.2; Table 6", "280 Ah RMSE, power law (pp)", "0.86", 100 * bath["rmse_pow"], 2)
chk("Sec. 4.2", "280 Ah ohmic resistance growth (%)", "34", 100 * bath["R0_growth_end"], 0)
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
chk("Sec. 3.4", "Mean discharge rate, 5 kWh (C)", "0.088", p5["Cavg_dis"], 3, "Print 0.088 (0.0885)")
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
chk("Sec. 4.4", "Scheduled-charging gain, measured (%)", "19", 100 * ms["sched_gain"], 0)
mf = ag["measured_fixed"]
chk("Sec. 4.4", "LFP 5.12 kWh life at measured demand, fixed pack (y)", "3.5", mf["S2"]["life_y"], 1)
chk("Sec. 4.4", "Lead-acid 6.0 kWh life at measured demand (months)", "12", 12 * mf["S1"]["life_y"], 0)
dlife = max(abs(ms[k]["life_y"] / sy_[k]["life_y"] - 1) for k in ("S1", "S2", "S2s", "S2f"))
drat = abs(ms["lfp_over_la_lcos"] / sy_["lfp_over_la_lcos"] - 1)
manual("Sec. 4.4", "'battery lives and the LFP/lead-acid LCOS ratio change by about 1 %'", "about 1 %",
       f"life {100 * dlife:.1f} %, ratio {100 * drat:.1f} %", "Correct" if max(dlife, drat) < 0.015 else "Inconsistent", "")
# ---------------------------------------------------------------- deterministic scenarios
chk("Sec. 4.5; Table 7", "S1 life (y)", "1.23", S["S1"]["first_life_y"], 2)
chk("Sec. 4.5", "S1 life (months)", "14.8", 12 * S["S1"]["first_life_y"], 1)
chk("Sec. 4.5", "S1 DoD when new (%)", "71", 100 * 3.54 / (0.92 * 0.9 * 6.0), 0)
chk("Sec. 4.5", "S1-4 DoD when new (%)", "89", 100 * 3.54 / (0.92 * 0.9 * 4.8), 0)
chk("Sec. 4.5; Table 7", "S1 LCOS", "61.3", S["S1"]["lcos"], 1)
chk("Table 7", "S1 cost per km", "2.09", S["S1"]["cost_per_km"], 2)
chk("Sec. 4.5; Table 7", "S1-4 LCOS", "89.7", S["S1-4"]["lcos"], 1)
chk("Sec. 4.5", "S1-4 life (months)", "6.7", 12 * S["S1-4"]["first_life_y"], 1)
chk("Sec. 4.5; Table 7", "S1b LCOS", "60.5", S["S1b"]["lcos"], 1)
chk("Table 7", "S1b cost per km", "2.06", S["S1b"]["cost_per_km"], 2)
chk("Sec. 4.5; Table 7", "S1b life (y)", "1.12", S["S1b"]["first_life_y"], 2)
chk("Table 7", "S2'' life (y)", "11.7", S["S2''"]["first_life_y"], 1)
chk("Table 7", "S2'' LCOS", "27.9", S["S2''"]["lcos"], 1)
chk("Sec. 4.5; Table 7", "S2'-f life (y)", "4.4", S["S2'-f"]["first_life_y"], 1)
chk("Sec. 4.5; Table 7", "S2'-f LCOS", "40.4", S["S2'-f"]["lcos"], 1)
chk("Sec. 4.5; Table 7", "S2-c LCOS", "42.0", S["S2-c"]["lcos"], 1)
chk("Sec. 4.5; Table 7", "S2'-c LCOS", "41.8", S["S2'-c"]["lcos"], 1)
chk("Sec. 4.5", "S2 LCOS relative to S1 (%)", "46", 100 * S["S2"]["lcos"] / S["S1"]["lcos"], 0)
chk("Sec. 4.5", "S2-f LCOS relative to S1 (%)", "71", 100 * S["S2-f"]["lcos"] / S["S1"]["lcos"], 0)
chk("Sec. 4.5", "S2'-f LCOS relative to S1 (%)", "66", 100 * S["S2'-f"]["lcos"] / S["S1"]["lcos"], 0)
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
chk("Sec. 4.7", "Station peaks reduction (%)", "56", 100 * (1 - max(st["LFP_scheduled"]) / max(st["LFP_uncontrolled"])), 0)
chk("Sec. 4.7", "Two-stage station peak (kW)", "57", sc["station"]["LFP_two_stage"]["peak_kW"], 0)
for (smax, strat), pr in {((1.0, "scheduled"), "27.5"), ((0.8, "uncontrolled"), "30.8"), ((0.8, "scheduled"), "30.4")}:
    v = [x for x in sc["soc_cap"] if x["mult"] == "nominal" and x["strategy"] == strat and abs(x["soc_max"] - smax) < 1e-9][0]
    chk("Table 10", f"Best LCOS, nominal, SOC cap {smax}, {strat}", pr, v["lcos"], 1)
v = [x for x in sc["soc_cap"] if x["mult"] == "field" and x["strategy"] == "scheduled" and abs(x["soc_max"] - 1.0) < 1e-9][0]
chk("Table 10", "Best LCOS, survey-anchored, no cap, scheduled", "39.7", v["lcos"], 1)
chk("Sec. 4.7", "Two-stage life gain median (%)", "18", 100 * mc["life_gain_two_stage"]["median"], 0)
chk("Sec. 4.7", "Two-stage LCOS gain median (%)", "8", 100 * mc["lcos_gain_two_stage"]["median"], 0)
chk("Sec. 4.7", "Scheduled LCOS gain median (%)", "10", 100 * mc["lcos_gain_sched"]["median"], 0)
chk("Sec. 4.7", "Scheduled LCOS gain 2.5 % (%)", "3", 100 * mc["lcos_gain_sched"]["lo95"], 0)
chk("Sec. 4.7", "Scheduled LCOS gain 97.5 % (%)", "21", 100 * mc["lcos_gain_sched"]["hi95"], 0)
chk("Sec. 4.7", "Scheduled life gain, nominal cells (%)", "21", 100 * mc["life_gain_sched_nominal"]["median"], 0)
chk("Sec. 4.7", "Scheduled LCOS gain, nominal cells (%)", "5", 100 * mc["lcos_gain_sched_nominal"]["median"], 0)
chk("Sec. 4.7", "Share of samples where scheduled is no worse", "1.00", mc["p_sched_better"], 2)
# ---------------------------------------------------------------- break-even lead-acid set life (primary result)
bl = load_json("breakeven_life_sobol.json")
BE = {(r_["lfp_case"], r_["strategy"]): r_ for r_ in bl["breakeven_life_mc"]}
for (case, strat), pm in {("nominal (x1.00)", "scheduled"): ("58", "28", "158"), ("280 Ah cell (x1.19)", "scheduled"): ("46", "22", "116"),
                          ("Sadil cells (x1.61)", "scheduled"): ("29", "15", "66"), ("field-anchored (x1.76)", "scheduled"): ("24", "13", "52"),
                          ("poor (x2.50)", "scheduled"): ("13", "7", "26"),
                          ("nominal fade, 43.5-month service life", "scheduled"): ("23", "13", "48"),
                          ("field-anchored (x1.76)", "uncontrolled"): ("19", "10", "42"), ("nominal (x1.00)", "uncontrolled"): ("51", "23", "144"),
                          ("field-anchored (x1.76)", "scheduled, r = 0.40"): ("19", "9", "50"),
                          ("nominal (x1.00)", "scheduled, r = 0.40"): ("28", "13", "88")}.items():
    rr = BE[(case, strat)]["life_be_mo"]
    for lab_, key, p_ in (("median", "median", pm[0]), ("2.5 %", "lo95", pm[1]), ("97.5 %", "hi95", pm[2])):
        chk("Abstract; Table 9; Fig. 12", f"Break-even set life, {case}, {strat}, {lab_} (months)", p_, rr[key], 0)
chk("Table 9", "Nominal cells: share beyond 15-year window (%)", "8.8", 100 * BE[("nominal (x1.00)", "scheduled")]["share_unresolved"], 1)
dpw = {x["days"]: x for x in bl["days_per_week"]}
chk("Sec. 4.10", "Deterministic break-even, survey-anchored, 7 days (months)", "29.5", dpw[7.0]["breakeven_life_mo_field"], 1)
chk("Sec. 4.10", "Deterministic break-even, survey-anchored, 6 days (months)", "28.8", dpw[6.0]["breakeven_life_mo_field"], 1)
chk("Sec. 4.10", "Lead-acid life at 6 days/week (months)", "17", 12 * dpw[6.0]["S1 lead-acid 6.0 kWh"]["life_y"], 0)
thr = {x["mult"]: x for x in bl["dod_b1_threshold"]}
chk("Sec. 4.7", "b1 at which a lower DoD limit becomes optimal, survey-anchored", "5", thr[1.76]["b1_threshold"], 0)
chk("Sec. 4.7", "b1 bootstrap upper 95 %", "0.84", thr[1.76]["b1_boot_hi95"], 2)
manual("Sec. 4.7", "Nominal cells: no lower DoD limit optimal up to b1 = 6", "> 6", str(thr[1.0]["b1_threshold"]),
       "Correct" if thr[1.0]["b1_threshold"] is None else "Inconsistent", "")
sfl = {x["index"]: x for x in bl["sobol_field_life"]}
for nm, pr in (("la_life_mo", "0.45"), ("cell_mult", "0.28"), ("price_la", "0.17"), ("price_lfp", "0.10")):
    chk("Sec. 4.9", f"S_T (set-life parameterisation) {nm}", pr, sfl[nm]["ST"], 2)
# ---------------------------------------------------------------- Monte Carlo and Sobol
chk("Table 8", "Lead-acid life median (months)", "21", 12 * mc["life_la"]["median"], 0)
chk("Table 8", "Lead-acid life 2.5 % (months)", "8", 12 * mc["life_la"]["lo95"], 0)
chk("Table 8", "Lead-acid life 97.5 % (months)", "36", 12 * mc["life_la"]["hi95"], 0)
chk("Abstract; Table 8", "LFP life (scheduled) median (y)", "4.3", mc["life_lfp_sched"]["median"], 1)
chk("Abstract; Table 8", "LFP life (scheduled) 2.5 %", "2.2", mc["life_lfp_sched"]["lo95"], 1)
chk("Abstract; Table 8", "LFP life (scheduled) 97.5 %", "10.9", mc["life_lfp_sched"]["hi95"], 1)
chk("Table 8", "LFP life (uncontrolled) median (y)", "3.4", mc["life_lfp_unc"]["median"], 1)
chk("Table 8", "LFP life nominal cells (y)", "11.5", mc["life_lfp_sched_nominal"]["median"], 1)
chk("Table 8", "Lead-acid LCOS median", "47.3", mc["lcos_la"]["median"], 1)
chk("Table 8", "LFP LCOS median (scheduled)", "42.9", mc["lcos_lfp_sched"]["median"], 1)
chk("Table 8", "Cost per km LA median", "1.91", mc["cpk_la"]["median"], 2)
chk("Table 8", "Cost per km LFP median", "1.69", mc["cpk_lfp_sched"]["median"], 2)
chk("Sec. 4.9; Table 11", "Share of samples with LFP cheaper (model-only)", "0.62", mc["p_lfp_cheaper"], 2)
chk("Abstract; Table 8", "Scheduled life gain median (%)", "23", 100 * mc["life_gain_sched"]["median"], 0)
chk("Abstract; Table 8", "Scheduled life gain 2.5 % (%)", "11", 100 * mc["life_gain_sched"]["lo95"], 0)
chk("Abstract; Table 8", "Scheduled life gain 97.5 % (%)", "45", 100 * mc["life_gain_sched"]["hi95"], 0)
chk("Sec. 3.7", "Sobol model runs", "16384", unc["n_sobol"], 0)
sob = {k: {r_["index"]: r_ for r_ in v} for k, v in unc["sobol"].items()}
for nm, pr in (("N100", "0.55"), ("cell_mult", "0.24"), ("price_la", "0.11"), ("price_lfp", "0.09")):
    chk("Sec. 4.9", f"S_T(LCOS difference) {nm}", pr, sob["DIFF"][nm]["ST"], 2)
rob = load_json("robustness.json")
dsc = {(x["case"], round(x["r"], 2)): x["p_lfp_cheaper"] for x in rob["discount"] if isinstance(x.get("r"), (int, float))}
for (cs, rr), pr in {("model", 0.25): "0.55", ("model", 0.4): "0.46", ("model", 0.6): "0.35"}.items():
    if (cs, rr) in dsc:
        chk("Table 11", f"Share LFP cheaper, {cs}, r = {rr}", pr, dsc[(cs, rr)], 2)
sym = {x["lead_acid"]: x for x in rob["leadacid_symmetry"] if x["case"] == "model"}
chk("Table 11", "Share LFP cheaper, lead-acid reserve 0.90 only", "0.57", sym["reserve 0.90 only"]["p_lfp_cheaper"], 2)
reo = {x["case"]: x for x in rob["reoptimised"]}
chk("Table 11", "Share LFP cheaper, both designs re-optimised", "0.63", reo["model"]["p_both_reoptimised"], 2)
chk("Table 11", "Share LFP cheaper, LFP design re-optimised", "0.64", reo["model"]["p_lfp_reoptimised"], 2)
dodb = {x["mult"]: x for x in rob["dod_bootstrap"]}
chk("Sec. 4.7", "DoD 80 % penalty, nominal, median (%)", "6.3", 100 * dodb[1.0]["cost_penalty_cap80_vs90_median"], 1)
chk("Sec. 4.7", "DoD 80 % penalty, survey-anchored, median (%)", "9.3", 100 * dodb[1.76]["cost_penalty_cap80_vs90_median"], 1)
la_ev = load_json("leadacid_evidence.json")
imp = {(x["E_kWh"], x["temp_accel"][:7]): x for x in la_ev["implied_N100"]}
r6 = imp[(6.0, "T2 = 25")]
for mo, pr in ((8, "220"), (12, "330"), (18, "490"), (24, "660")):
    chk("Table 13", f"Implied N100, 6.0 kWh, {mo} months", pr, r6[f"N100_{mo}mo"], 0)
mcl = {x["case"]: x for x in la_ev["monte_carlo"]}
chk("Table 11", "Share, field 8-18 months, LFP 1.76-2.5", "0.74", mcl["Set life 8-18 months; LFP multiplier 1.76-2.5"]["p_lfp_cheaper"], 2)
chk("Table 11", "Share, field 8-24 months, LFP 1.76-2.5", "0.56", mcl["Set life 8-24 months; LFP multiplier 1.76-2.5"]["p_lfp_cheaper"], 2)
chk("Table 11", "Share, field 8-18 months, LFP 1.0-2.5", "0.86", mcl["Set life 8-18 months; LFP multiplier 1.0-2.5"]["p_lfp_cheaper"], 2)
chk("Table 11", "Share, field 8-18 months, LFP service-life cap", "0.92",
    mcl["Set life 8-18 months; LFP nominal fade + 43.5-month service life"]["p_lfp_cheaper"], 2)
det = {x["case"]: x for x in la_ev["deterministic"]}
chk("Sec. 4.10", "Lead-acid 6.0 kWh life without derating (months)", "17.8", det["No rate/efficiency derating"]["life_mo_6.0"], 1)
chk("Sec. 4.10", "Lead-acid 6.0 kWh life, reserve only (months)", "15.9", det["Derating 0.90 only (same 10 % reserve as LFP)"]["life_mo_6.0"], 1)
chk("Sec. 4.10", "Lead-acid 4.8 kWh life without derating (months)", "14.3", det["No rate/efficiency derating"]["life_mo_4.8"], 1)
# ---------------------------------------------------------------- GMP audit (Supplementary Material, Section S2)
chk("Supp. S2", "corr(cell sum, pack V)", "-0.003", gmp["corr_cellsum_packV"], 3)
chk("Supp. S2", "KS p (current)", "0.35", gmp["current_ks_uniform_p"], 2)
chk("Supp. S2", "Shapiro p (temperature)", "0.60", gmp["temperature_shapiro_p"], 2)
# ---------------------------------------------------------------- items recomputed from the raw TUM files
from tum_data import load_calendar
_cal = load_calendar()
_g = _cal[_cal.T_C == 40].sort_values("t_h").groupby("SOC").q_rel.last().mul(-1).add(1).mul(100)
chk("Sec. 4.1", "40 degC/100 % SOC loss after 29 months (%)", "13.6", _g.loc[1.0], 1)
chk("Sec. 4.1", "40 degC/0 % SOC loss after 29 months (%)", "3.5", _g.loc[0.0], 1)
manual("Introduction", "Hasan: lead-acid life under a year, sometimes 4-6 months; >1 million rickshaws; 8-10 h charging", "",
       "full text not accessible in this revision", "Cannot verify",
       "Authors must check against the full text of [hasan2020] before submission")
manual("Sec. 2.1; Sec. 5", "Bharathamani 2025: 750-800 Ah for 6 Ah cells = 125-133 FEC", "125-135",
       f"{750 / 6:.0f}-{800 / 6:.0f} FEC", "Correct", "End criterion not stated in abstract; authors must read the full text")
df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "audit_numbers.csv"), index=False)
with open(os.path.join(RES, "audit_numbers.md"), "w", encoding="utf-8") as f:
    f.write("| Location | Quantity | Reported | Recalculated | Difference | Status | Required correction |\n|---|---|---|---|---|---|---|\n")
    for r_ in rows:
        f.write("| " + " | ".join(str(r_[k]).replace("|", "/") for k in ("location", "quantity", "reported", "recalculated", "difference", "status", "correction")) + " |\n")
print(df.status.value_counts().to_string())
print(df[df.status != "Correct"][["location", "quantity", "reported", "recalculated", "status"]].to_string())
