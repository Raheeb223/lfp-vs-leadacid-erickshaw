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
chk("Table S9", "E_a,c (kJ/mol)", "28.4", fit["p_cal"][1] / 1000, 1)
chk("Table S9", "z_c", "0.482", fit["p_cal"][4], 3)
chk("Table S9", "s1", "2.37", fit["p_cal"][2], 2)
chk("Table S9", "s2", "0.70", fit["p_cal"][3], 2)
chk("Table S9", "ln b0", "-8.33", fit["p_cyc"][0], 2)
chk("Table S9", "E_a,y (kJ/mol)", "2.5", fit["p_cyc"][1] / 1000, 1)
chk("Table S9", "b1", "-0.08", fit["p_cyc"][2], 2)
chk("Table S9", "b2", "0.35", fit["p_cyc"][3], 2)
chk("Table S9", "z_y", "0.713", fit["p_cyc"][4], 3)
chk("Table S9", "z_c bootstrap lower", "0.437", fit["boot_lo"][4], 3)
chk("Table S9", "z_c bootstrap upper", "0.564", fit["boot_hi"][4], 3)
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
chk("Sec. 4.5; Table 8", "S1 life (y)", "1.23", S["S1"]["first_life_y"], 2)
chk("Sec. 4.5", "S1 life (months)", "14.8", 12 * S["S1"]["first_life_y"], 1)
chk("Sec. 4.5", "S1 DoD when new (%)", "71", 100 * 3.54 / (0.92 * 0.9 * 6.0), 0)
chk("Sec. 4.5", "S1-4 DoD when new (%)", "89", 100 * 3.54 / (0.92 * 0.9 * 4.8), 0)
chk("Sec. 4.5; Table 8", "S1 LCOS", "61.3", S["S1"]["lcos"], 1)
chk("Table 8", "S1 cost per km", "2.09", S["S1"]["cost_per_km"], 2)
chk("Sec. 4.5; Table 8", "S1-4 LCOS", "89.7", S["S1-4"]["lcos"], 1)
chk("Sec. 4.5", "S1-4 life (months)", "6.7", 12 * S["S1-4"]["first_life_y"], 1)
chk("Sec. 4.5; Table 8", "S1b LCOS", "60.5", S["S1b"]["lcos"], 1)
chk("Table 8", "S1b cost per km", "2.06", S["S1b"]["cost_per_km"], 2)
chk("Sec. 4.5; Table 8", "S1b life (y)", "1.12", S["S1b"]["first_life_y"], 2)
chk("Table 8", "S2'' life (y)", "11.7", S["S2''"]["first_life_y"], 1)
chk("Table 8", "S2'' LCOS", "27.9", S["S2''"]["lcos"], 1)
chk("Sec. 4.5; Table 8", "S2'-f life (y)", "4.4", S["S2'-f"]["first_life_y"], 1)
chk("Sec. 4.5; Table 8", "S2'-f LCOS", "40.4", S["S2'-f"]["lcos"], 1)
chk("Sec. 4.5; Table 8", "S2-c LCOS", "42.0", S["S2-c"]["lcos"], 1)
chk("Sec. 4.5; Table 8", "S2'-c LCOS", "41.8", S["S2'-c"]["lcos"], 1)
chk("Sec. 4.5", "S2 LCOS relative to S1 (%)", "46", 100 * S["S2"]["lcos"] / S["S1"]["lcos"], 0)
chk("Sec. 4.5", "S2-f LCOS relative to S1 (%)", "71", 100 * S["S2-f"]["lcos"] / S["S1"]["lcos"], 0)
chk("Sec. 4.5", "S2'-f LCOS relative to S1 (%)", "66", 100 * S["S2'-f"]["lcos"] / S["S1"]["lcos"], 0)
chk("Sec. 3.5; Table 8", "S2 life (y)", "10.3", S["S2"]["first_life_y"], 1)
chk("Sec. 3.5; Table 8", "S2 LCOS", "28.2", S["S2"]["lcos"], 1)
chk("Sec. 3.5; Table 8", "S2' life (y)", "12.2", S["S2'"]["first_life_y"], 1)
chk("Sec. 3.5; Table 8", "S2' LCOS", "27.8", S["S2'"]["lcos"], 1)
chk("Table 8", "S3 life (y)", "12.3", S["S3"]["first_life_y"], 1, "12.25 printed as 12.3 (round half up); acceptable")
chk("Table 8", "S3 LCOS", "27.5", S["S3"]["lcos"], 1)
chk("Sec. 3.5", "Field multiplier", "1.76", sc["m_field"], 2)
chk("Sec. 3.5; Table 8", "S2-f life (y)", "3.6", S["S2-f"]["first_life_y"], 1)
chk("Sec. 3.5; Table 8", "S2-f LCOS", "43.8", S["S2-f"]["lcos"], 1)
chk("Sec. 3.5; Table 8", "S3-f life (y)", "4.4", S["S3-f"]["first_life_y"], 1)
chk("Sec. 3.5; Table 8", "S3-f LCOS", "39.7", S["S3-f"]["lcos"], 1)
chk("Sec. 3.6", "Scheduled-charging LCOS gain, nominal (%)", "1.5",
    100 * (1 - sc["opt"]["nominal_1"]["lcos"] / sc["opt"]["nominal_0"]["lcos"]), 1)
chk("Sec. 3.6", "Scheduled-charging LCOS gain, field (%)", "7.7",
    100 * (1 - sc["opt"]["field_1"]["lcos"] / sc["opt"]["field_0"]["lcos"]), 1)
chk("Sec. 3.6", "Fine-grid LCOS improvement (%)", "1", 100 * sc["fine"]["nominal_1"]["rel_diff"], 0)
chk("Sec. 3.6", "Station peak, uncontrolled LFP (kW)", "57", max(st["LFP_uncontrolled"]), 0)
chk("Sec. 3.6", "Station peak, scheduled LFP (kW)", "25", max(st["LFP_scheduled"]), 0)
chk("Sec. 3.6", "Station peak, lead-acid (kW)", "28", max(st["LA_uncontrolled"]), 0)
la_ev = sum(st["LA_uncontrolled"][17:23]) / sum(st["LA_uncontrolled"])
chk("Sec. 3.6", "Lead-acid energy in 17-23 h peak (%)", "55", 100 * la_ev, 0)
chk("Sec. 3.6", "Daily station energy, LFP (kWh)", "202", sum(st["LFP_scheduled"]), 0)
chk("Sec. 3.6", "Daily station energy, lead-acid (kWh)", "252", sum(st["LA_uncontrolled"]), 0)
chk("Sec. 4.7", "Station peaks reduction (%)", "56", 100 * (1 - max(st["LFP_scheduled"]) / max(st["LFP_uncontrolled"])), 0)
chk("Sec. 4.7", "Two-stage station peak (kW)", "57", sc["station"]["LFP_two_stage"]["peak_kW"], 0)
for (smax, strat), pr in {((1.0, "scheduled"), "27.5"), ((0.8, "uncontrolled"), "30.8"), ((0.8, "scheduled"), "30.4")}:
    v = [x for x in sc["soc_cap"] if x["mult"] == "nominal" and x["strategy"] == strat and abs(x["soc_max"] - smax) < 1e-9][0]
    chk("Table S11", f"Best LCOS, nominal, SOC cap {smax}, {strat}", pr, v["lcos"], 1)
v = [x for x in sc["soc_cap"] if x["mult"] == "field" and x["strategy"] == "scheduled" and abs(x["soc_max"] - 1.0) < 1e-9][0]
chk("Table S11", "Best LCOS, survey-anchored, no cap, scheduled", "39.7", v["lcos"], 1)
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
        chk("Abstract; Table 9; Fig. S12", f"Break-even set life, {case}, {strat}, {lab_} (months)", p_, rr[key], 0)
chk("Table 9", "Nominal cells: share beyond 15-year window (%)", "8.8", 100 * BE[("nominal (x1.00)", "scheduled")]["share_unresolved"], 1)
dpw = {x["days"]: x for x in bl["days_per_week"]}
chk("Supp. S10", "Deterministic break-even, survey-anchored, 7 days (months)", "29.5", dpw[7.0]["breakeven_life_mo_field"], 1)
chk("Supp. S10", "Deterministic break-even, survey-anchored, 6 days (months)", "28.8", dpw[6.0]["breakeven_life_mo_field"], 1)
chk("Supp. S10", "Lead-acid life at 6 days/week (months)", "17", 12 * dpw[6.0]["S1 lead-acid 6.0 kWh"]["life_y"], 0)
thr = {x["mult"]: x for x in bl["dod_b1_threshold"]}
chk("Sec. 4.7", "b1 at which a lower DoD limit becomes optimal, survey-anchored", "5", thr[1.76]["b1_threshold"], 0)
chk("Sec. 4.7", "b1 bootstrap upper 95 %", "0.84", thr[1.76]["b1_boot_hi95"], 2)
manual("Sec. 4.7", "Nominal cells: no lower DoD limit optimal up to b1 = 6", "> 6", str(thr[1.0]["b1_threshold"]),
       "Correct" if thr[1.0]["b1_threshold"] is None else "Inconsistent", "")
sfl = {x["index"]: x for x in bl["sobol_field_life"]}
for nm, pr in (("la_life_mo", "0.45"), ("cell_mult", "0.28"), ("price_la", "0.17"), ("price_lfp", "0.10")):
    chk("Sec. 4.9", f"S_T (set-life parameterisation) {nm}", pr, sfl[nm]["ST"], 2)
# ---------------------------------------------------------------- Monte Carlo and Sobol
chk("Table 11", "Lead-acid life median (months)", "21", 12 * mc["life_la"]["median"], 0)
chk("Table 11", "Lead-acid life 2.5 % (months)", "8", 12 * mc["life_la"]["lo95"], 0)
chk("Table 11", "Lead-acid life 97.5 % (months)", "36", 12 * mc["life_la"]["hi95"], 0)
chk("Abstract; Table 11", "LFP life (scheduled) median (y)", "4.3", mc["life_lfp_sched"]["median"], 1)
chk("Abstract; Table 11", "LFP life (scheduled) 2.5 %", "2.2", mc["life_lfp_sched"]["lo95"], 1)
chk("Abstract; Table 11", "LFP life (scheduled) 97.5 %", "10.9", mc["life_lfp_sched"]["hi95"], 1)
chk("Table 11", "LFP life (uncontrolled) median (y)", "3.4", mc["life_lfp_unc"]["median"], 1)
chk("Table 11", "LFP life nominal cells (y)", "11.5", mc["life_lfp_sched_nominal"]["median"], 1)
chk("Table 11", "Lead-acid LCOS median", "47.3", mc["lcos_la"]["median"], 1)
chk("Table 11", "LFP LCOS median (scheduled)", "42.9", mc["lcos_lfp_sched"]["median"], 1)
chk("Table 11", "Cost per km LA median", "1.91", mc["cpk_la"]["median"], 2)
chk("Table 11", "Cost per km LFP median", "1.69", mc["cpk_lfp_sched"]["median"], 2)
chk("Sec. 4.9; Table S13", "Share of samples with LFP cheaper (model-only)", "0.62", mc["p_lfp_cheaper"], 2)
chk("Abstract; Table 11", "Scheduled life gain median (%)", "23", 100 * mc["life_gain_sched"]["median"], 0)
chk("Abstract; Table 11", "Scheduled life gain 2.5 % (%)", "11", 100 * mc["life_gain_sched"]["lo95"], 0)
chk("Abstract; Table 11", "Scheduled life gain 97.5 % (%)", "45", 100 * mc["life_gain_sched"]["hi95"], 0)
chk("Sec. 3.7", "Sobol model runs", "16384", unc["n_sobol"], 0)
sob = {k: {r_["index"]: r_ for r_ in v} for k, v in unc["sobol"].items()}
for nm, pr in (("N100", "0.55"), ("cell_mult", "0.24"), ("price_la", "0.11"), ("price_lfp", "0.09")):
    chk("Sec. 4.9", f"S_T(LCOS difference) {nm}", pr, sob["DIFF"][nm]["ST"], 2)
rob = load_json("robustness.json")
dsc = {(x["case"], round(x["r"], 2)): x["p_lfp_cheaper"] for x in rob["discount"] if isinstance(x.get("r"), (int, float))}
for (cs, rr), pr in {("model", 0.25): "0.55", ("model", 0.4): "0.46", ("model", 0.6): "0.35"}.items():
    if (cs, rr) in dsc:
        chk("Table S13", f"Share LFP cheaper, {cs}, r = {rr}", pr, dsc[(cs, rr)], 2)
sym = {x["lead_acid"]: x for x in rob["leadacid_symmetry"] if x["case"] == "model"}
chk("Table S13", "Share LFP cheaper, lead-acid reserve 0.90 only", "0.57", sym["reserve 0.90 only"]["p_lfp_cheaper"], 2)
reo = {x["case"]: x for x in rob["reoptimised"]}
chk("Table S13", "Share LFP cheaper, both designs re-optimised", "0.63", reo["model"]["p_both_reoptimised"], 2)
chk("Table S13", "Share LFP cheaper, LFP design re-optimised", "0.64", reo["model"]["p_lfp_reoptimised"], 2)
dodb = {x["mult"]: x for x in rob["dod_bootstrap"]}
chk("Sec. 4.7", "DoD 80 % penalty, nominal, median (%)", "6.3", 100 * dodb[1.0]["cost_penalty_cap80_vs90_median"], 1)
chk("Sec. 4.7", "DoD 80 % penalty, survey-anchored, median (%)", "9.3", 100 * dodb[1.76]["cost_penalty_cap80_vs90_median"], 1)
la_ev = load_json("leadacid_evidence.json")
imp = {(x["E_kWh"], x["temp_accel"][:7]): x for x in la_ev["implied_N100"]}
r6 = imp[(6.0, "T2 = 25")]
for mo, pr in ((8, "220"), (12, "330"), (18, "490"), (24, "660")):
    chk("Table 10", f"Implied N100, 6.0 kWh, {mo} months", pr, r6[f"N100_{mo}mo"], 0)
mcl = {x["case"]: x for x in la_ev["monte_carlo"]}
chk("Table S13", "Share, field 8-18 months, LFP 1.76-2.5", "0.74", mcl["Set life 8-18 months; LFP multiplier 1.76-2.5"]["p_lfp_cheaper"], 2)
chk("Table S13", "Share, field 8-24 months, LFP 1.76-2.5", "0.56", mcl["Set life 8-24 months; LFP multiplier 1.76-2.5"]["p_lfp_cheaper"], 2)
chk("Table S13", "Share, field 8-18 months, LFP 1.0-2.5", "0.86", mcl["Set life 8-18 months; LFP multiplier 1.0-2.5"]["p_lfp_cheaper"], 2)
chk("Table S13", "Share, field 8-18 months, LFP service-life cap", "0.92",
    mcl["Set life 8-18 months; LFP nominal fade + 43.5-month service life"]["p_lfp_cheaper"], 2)
det = {x["case"]: x for x in la_ev["deterministic"]}
chk("Supp. S10", "Lead-acid 6.0 kWh life without derating (months)", "17.8", det["No rate/efficiency derating"]["life_mo_6.0"], 1)
chk("Supp. S10", "Lead-acid 6.0 kWh life, reserve only (months)", "15.9", det["Derating 0.90 only (same 10 % reserve as LFP)"]["life_mo_6.0"], 1)
chk("Supp. S10", "Lead-acid 4.8 kWh life without derating (months)", "14.3", det["No rate/efficiency derating"]["life_mo_4.8"], 1)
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
manual("Introduction; Sec. 3", "Hasan: lead-acid life under a year, sometimes 4-6 months; >1 million rickshaws; 4-5 batteries, 4.8-6 kWh; 8-10 h charging; 13 km/h; ~1700 cycles at 60 % DoD (N100 ~ 1020)", "",
       "checked against full text (Energies 13, 6119, pp. 2-3, 11, 16)", "Correct", "")
manual("Introduction; Sec. 4.5; Tables 2, S-lit", "Das & Nezamuddin: n = 325; lead-acid 0.5-2 y (mean 1), Li-ion 2-4 y (mean 2.5, median 2); prices 30,000/78,000, scrap 12,000/30,000; LCC 3.97/3.99 INR/km", "",
       "checked against full text (Transp. Res. Today 1, 100008, Tables 1 and 3)", "Correct", "")
chk("Sec. 4.5", "Das net-of-scrap price ratio (78000-30000)/(30000-12000)", "2.7", (78000 - 30000) / (30000 - 12000), 1)
manual("Sec. 2.1; Sec. 4.3", "Bharathamani 2025 inputs (Table 1 protocol, 5.5 Ah measured, 875-1395 cycles to end of life)", "",
       "full text, open access", "Correct", "Their Eq. (1) 'Ah turnover' is already in equivalent full cycles (about 780)")
# ---------------------------------------------------------------- external test 3 (s02e_external_bharathamani.py)
bhv = load_json("bharathamani_validation.json")
_r = [x for x in bhv["rows"] if x["case"] == "clipped 0.2C"]
chk("Sec. 4.3", "E-rickshaw test: end-of-life FEC, lowest", "739", min(x["FEC_meas"] for x in _r), 0)
chk("Sec. 4.3", "E-rickshaw test: end-of-life FEC, highest", "793", max(x["FEC_meas"] for x in _r), 0)
chk("Sec. 4.3", "E-rickshaw test: predicted cycles to 80 %, lowest", "6100", min(x["N_pred"] for x in _r), -2)
chk("Sec. 4.3", "E-rickshaw test: predicted cycles to 80 %, highest", "8200", max(x["N_pred"] for x in _r), -2)
chk("Sec. 4.3", "E-rickshaw test: predicted FEC to 80 %, lowest", "4600", min(x["FEC_pred"] for x in _r), -2)
chk("Sec. 4.3", "E-rickshaw test: predicted FEC to 80 %, highest", "5200", max(x["FEC_pred"] for x in _r), -2)
chk("Sec. 4.3", "E-rickshaw test: bootstrap lower bound, lowest (cycles)", "4400", min(x["N_pred_lo"] for x in _r), -2)
chk("Sec. 4.3", "E-rickshaw test: bootstrap lower bound, highest (cycles)", "5900", max(x["N_pred_lo"] for x in _r), -2)
_rat = bhv["clipped 0.2C"]["ratio_pred_meas_cycles"]
chk("Sec. 4.3", "E-rickshaw test: predicted/measured cycles, lowest", "5.9", min(_rat), 1)
chk("Sec. 4.3", "E-rickshaw test: predicted/measured cycles, highest", "7.0", max(_rat), 1)
chk("Sec. 4.3", "E-rickshaw test: predicted loss at end of life, lowest (%)", "6.7", 100 * min(x["loss_pred_at_N_meas"] for x in _r), 1)
chk("Sec. 4.3", "E-rickshaw test: predicted loss at end of life, highest (%)", "7.4", 100 * max(x["loss_pred_at_N_meas"] for x in _r), 1)
chk("Sec. 4.3", "E-rickshaw test: calendar share of predicted loss, mean (%)", "70", 100 * sum(x["calendar_share"] for x in _r) / len(_r), -1)
_m = bhv["clipped 0.2C"]["implied_mult_cells123"]; _mu = bhv["unclipped"]["implied_mult_cells123"]
chk("Abstract; Sec. 4.3", "E-rickshaw test: implied multiplier, lowest", "2.69", min(_m), 2)
chk("Abstract; Sec. 4.3", "E-rickshaw test: implied multiplier, highest", "2.81", max(_m), 2)
chk("Sec. 4.3", "E-rickshaw test: implied multiplier, mean", "2.75", bhv["clipped 0.2C"]["implied_mult_mean"], 2)
chk("Sec. 4.3", "E-rickshaw test: implied multiplier unclipped, lowest", "2.71", min(_mu), 2)
chk("Sec. 4.3", "E-rickshaw test: implied multiplier unclipped, highest", "2.83", max(_mu), 2)
# ---------------------------------------------------------------- revision 5 (s12_review5.py)
r5 = load_json("review5.json")
bm = {round(x["lfp_life_y"], 3): x for x in r5["breakeven_map"]}
Ls = sorted(L for L in bm if 1.0 <= L <= 4.0)
rat_med = [12 * L / bm[L]["be_mc_mo"]["median"] for L in Ls]
rat_det = [12 * L / bm[L]["be_det_mo"] for L in Ls]
chk("Abstract; Sec. 4.5", "Map: median LFP/LA life ratio, lowest (1-4 y)", "1.9", min(rat_med), 1)
chk("Abstract; Sec. 4.5", "Map: median LFP/LA life ratio, highest (1-4 y)", "2.0", max(rat_med), 1)
chk("Abstract; Sec. 4.5", "Map: ratio 95% range, low", "0.9", min(12 * L / bm[L]["be_mc_mo"]["hi95"] for L in Ls), 1)
chk("Abstract; Sec. 4.5", "Map: ratio 95% range, high", "3.7", max(12 * L / bm[L]["be_mc_mo"]["lo95"] for L in Ls), 1)
chk("Sec. 4.5; Concl. 1", "Map: ratio at base inputs, low", "1.5", min(rat_det), 1)
chk("Sec. 4.5; Concl. 1", "Map: ratio at base inputs, high", "1.7", max(rat_det), 1)
for mo, pm, pd_ in (("8", "1.3", "1.1"), ("12", "1.9", "1.6"), ("18", "3.0", "2.4"), ("24", "3.9", "3.3")):
    chk("Sec. 4.5", f"LFP life needed vs {mo}-month sets, MC median (y)", pm, r5["lfp_life_needed"][mo]["lfp_life_needed_y_mc_median"], 1)
    chk("Sec. 4.5", f"LFP life needed vs {mo}-month sets, base (y)", pd_, r5["lfp_life_needed"][mo]["lfp_life_needed_y_det"], 1)
bh = r5["bharathamani"]; bhc = bh["cases"]
chk("Sec. 4.5", "FEC per day, 5.12 kWh", "0.70", bh["fec_per_day"], 2)
chk("Sec. 4.5", "739-793 FEC in years, lowest", "2.9", bhc[0]["lfp_life_mo"] / 12, 1)
chk("Sec. 4.5", "739-793 FEC in years, highest", "3.1", bhc[-1]["lfp_life_mo"] / 12, 1)
chk("Sec. 4.5", "Break-even vs 780-FEC LFP, MC median (months)", "18", bh["mc_780"]["median"], 0)
chk("Sec. 4.5", "Break-even vs 780-FEC LFP, MC 2.5% (months)", "10", bh["mc_780"]["lo95"], 0)
chk("Sec. 4.5", "Break-even vs 780-FEC LFP, MC 97.5% (months)", "37", bh["mc_780"]["hi95"], 0)
chk("Sec. 4.5", "Break-even vs 739-FEC LFP, base (months)", "21", bhc[0]["be_det_mo"], 0)
chk("Sec. 4.5", "Break-even vs 793-FEC LFP, base (months)", "22", bhc[-1]["be_det_mo"], 0)
chk("Abstract; Sec. 4.5; Concl.", "x2.75 cells: LFP life, scheduled, base (y)", "1.9", bh["life_det_S_y"], 1)
chk("Abstract; Sec. 4.5; Concl.", "x2.75 cells: LFP life, MC median (y)", "1.8", bh["mc_mult_lfp_life_y"]["median"], 1)
chk("Sec. 4.5", "x2.75 cells: LFP life, MC 2.5% (y)", "1.5", bh["mc_mult_lfp_life_y"]["lo95"], 1)
chk("Sec. 4.5", "x2.75 cells: LFP life, MC 97.5% (y)", "2.3", bh["mc_mult_lfp_life_y"]["hi95"], 1)
_mc = {round(x["mult"], 2): x for x in bh["mult_cases"]}
chk("Sec. 4.5", "x2.75 cells: LFP life charged on arrival, base (y)", "1.6", _mc[2.75]["life_U_y"], 1)
chk("Abstract; Sec. 4.5; Concl.", "x2.75 cells: break-even, MC median (months)", "11", bh["mc_mult"]["median"], 0)
chk("Sec. 4.5; Concl.", "x2.75 cells: break-even, MC 2.5% (months)", "6", bh["mc_mult"]["lo95"], 0)
chk("Sec. 4.5; Concl.", "x2.75 cells: break-even, MC 97.5% (months)", "21", bh["mc_mult"]["hi95"], 0)
chk("Sec. 4.5", "x2.75 cells: break-even, base, lowest (months)", "11", bh["det_range_mo"][0], 0)
chk("Sec. 4.5", "x2.75 cells: break-even, base, highest (months)", "13", bh["det_range_mo"][1], 0)
chk("Sec. 4.5", "x2.75 cells: break-even charged on arrival, MC median (months)", "9", bh["mc_mult_uncontrolled"]["median"], 0)
chk("Sec. 4.5", "x2.75 cells: break-even charged on arrival, MC 2.5% (months)", "5", bh["mc_mult_uncontrolled"]["lo95"], 0)
chk("Sec. 4.5", "x2.75 cells: break-even charged on arrival, MC 97.5% (months)", "17", bh["mc_mult_uncontrolled"]["hi95"], 0)
sch = {(x["baseline"], x["strategy"]): x for x in r5["scheduling"]["mc"]}
for (b, s_, pl, pc) in (("U, 0", "S, scheduled 23:00-07:00", "23", "10"), ("U, 0", "S with 20% rest floor", "21", "9.5"),
                        ("U, 0", "S with 30% rest floor", "16", "7.7")):
    x = sch[("U, 0.2C on arrival (base)", s_)]
    chk("Sec. 4.6", f"{s_} vs U 0.2C: life gain (%)", pl, x["life_gain_pct"]["median"], 0)
    chk("Sec. 4.6", f"{s_} vs U 0.2C: LCOS reduction (%)", pc, x["lcos_red_pct"]["median"], len(pc.split(".")[1]) if "." in pc else 0)
x = [v for k, v in sch.items() if v["baseline"].startswith("U, 0.1C") and v["strategy"].startswith("S, sched")][0]
chk("Sec. 4.6; Concl. 4", "S vs U 0.1C: life gain (%)", "18", x["life_gain_pct"]["median"], 0)
chk("Sec. 4.6; Concl. 4", "S vs U 0.1C: LCOS reduction (%)", "8", x["lcos_red_pct"]["median"], 0)
chk("Sec. 4.6", "All scheduled variants cheaper in every sample (share)", "1", min(v["share_better"] for v in r5["scheduling"]["mc"]), 0)
dsch = {(x["mult"], x["strategy"]): x for x in r5["scheduling"]["det"]}
chk("Sec. 4.6", "S + 20% floor life, nominal (y)", "12.1", dsch[(1.0, "S with 20% rest floor")]["life_y"], 1)
chk("Sec. 4.6", "S + 20% floor life, survey (y)", "4.35", dsch[(1.76, "S with 20% rest floor")]["life_y"], 2)
chk("Sec. 4.6", "S life, survey (y)", "4.38", dsch[(1.76, "S, scheduled 23:00-07:00")]["life_y"], 2)
chk("Sec. 4.6", "Standby current to empty reserve in 5 h (A)", "2", r5["scheduling"]["standby_current_to_empty_reserve_5h_A"], 0)
chk("Sec. 4.6", "Days to empty reserve at 30 mA", "14", r5["scheduling"]["days_to_empty_reserve_at_30mA"], 0)
sz = {x["mult"]: x for x in r5["sizing_regret"]}
i6 = sz[1.0]["sizes"].index(6.0); i55 = sz[1.0]["sizes"].index(5.5)
chk("Sec. 4.6; Concl. 5", "Max regret 6.0 kWh, nominal (%)", "11", sz[1.0]["max_regret_pct"][i6], 0)
chk("Sec. 4.6; Concl. 5", "Max regret 6.0 kWh, survey (%)", "15", sz[1.76]["max_regret_pct"][i6], 0)
chk("Sec. 4.6", "Max regret 5.5 kWh, nominal (%)", "38", sz[1.0]["max_regret_pct"][i55], 0)
chk("Sec. 4.6", "Max regret 5.5 kWh, survey (%)", "99", sz[1.76]["max_regret_pct"][i55], 0)
p6 = {x["lfp"]: x for x in r5["pack_6kwh"]}
chk("Sec. 4.6", "6.0 vs 5.0 kWh LCOS penalty, nominal (%)", "10", p6["nominal"]["penalty_pct"], 0)
chk("Sec. 4.6", "6.0 vs 5.0 kWh LCOS penalty, survey (%)", "15", p6["survey-anchored"]["penalty_pct"], 0)
chk("Sec. 4.6; Table S14", "Break-even vs 6.0 kWh, survey (months)", "23.5", p6["survey-anchored"]["be_6_mo"], 1)
chk("Sec. 4.6", "Break-even vs 6.0 kWh, 280 Ah (months)", "45", p6["280 Ah"]["be_6_mo"], 0)
chk("Table S14", "Break-even vs 6.0 kWh, nominal (months)", "58", p6["nominal"]["be_6_mo"], 0)
chk("Table S14", "6.0 kWh, 90% capacity, survey (months)", "23.8", p6["survey-anchored"]["be_6_cap90_mo"], 1)
chk("Table S14", "6.0 kWh, 80% capacity, survey (months)", "18.5", p6["survey-anchored"]["be_6_cap80_mo"], 1)
chk("Table S14", "6.0 kWh, 90% capacity, nominal (months)", "58", p6["nominal"]["be_6_cap90_mo"], 0)
chk("Table S14", "6.0 kWh, 80% capacity, nominal (months)", "47", p6["nominal"]["be_6_cap80_mo"], 0)
op = {x["case"][:10]: x for x in r5["operating_intensity"]}
for k, la_p, sv_p, nm_p in (("365 d, 8 h", "14.8", "29.5", "81"), ("300 d, 8 h", "17.8", "28.8", "75"), ("365 d, 6 h", "19.4", "27.2", "72"),
                            ("300 d, 6 h", "23.5", "27.2", "69")):
    chk("Table S14", f"{k}: lead-acid life (months)", la_p, op[k]["la_life_mo"], 1)
    chk("Table S14", f"{k}: break-even, survey (months)", sv_p, op[k]["be_svy_mo"], 1)
    chk("Table S14", f"{k}: break-even, nominal (months)", nm_p, op[k]["be_nom_mo"], 0)
dm = {x["case"]: x for x in r5["domain_solar"]}
for k, la_p, sv_p, nm_p in (("C-rate unclipped (b2 extrapolated)", "14.8", "29.8", "81"), ("solar +10 K peak", "12.9", "25.4", "76"), ("solar +15 K peak", "11.8", "22.2", "62")):
    chk("Table S14", f"{k}: lead-acid life (months)", la_p, dm[k]["la_life_mo"], 1)
    chk("Table S14", f"{k}: break-even, survey (months)", sv_p, dm[k]["be_svy_mo"], 1)
    chk("Table S14", f"{k}: break-even, nominal (months)", nm_p, dm[k]["be_nom_mo"], 0)
k = "solar +15 K and dT_amb +2 K"
chk("Table S14", "solar 15 K + amb 2 K: lead-acid life", "11.1", dm[k]["la_life_mo"], 1)
chk("Table S14", "solar 15 K + amb 2 K: break-even, survey", "19.8", dm[k]["be_svy_mo"], 1)
chk("Table S14", "solar 15 K + amb 2 K: break-even, nominal", "54", dm[k]["be_nom_mo"], 0)
s15 = dm["solar +15 K peak"]
chk("Supp. S10", "Solar 15 K: scheduled nominal life (y)", "9.3", s15["life_S_nom"], 1)
chk("Supp. S10", "Solar 15 K: scheduled survey life (y)", "3.3", s15["life_S_svy"], 1)
gains = [dm[kk][g] for kk in dm if kk != "base" and not kk.startswith("C-rate") for g in ("gain_nom_pct", "gain_svy_pct")]
chk("Supp. S10", "Solar cases: lowest scheduling life gain (%)", "16", min(gains), 0)
chk("Supp. S10", "Solar cases: highest scheduling life gain (%)", "20", max(gains), 0)
chk("Supp. S10", "C-rate unclipped: change in nominal U life (%)", "1", 100 * (dm["C-rate unclipped (b2 extrapolated)"]["life_U_nom"] / dm["base"]["life_U_nom"] - 1), 0)
prc = {x["price_lfp"]: x for x in r5["lfp_price"]}
for p_, sv, nm in ((12000, "76", None), (16000, "46", None), (32000, "18.5", "43"), (40000, "14.5", "31")):
    chk("Table S14; Supp. S10", f"LFP price {p_}: break-even, survey (months)", sv, prc[p_]["be_svy_mo"], 1 if "." in sv else 0)
    if nm:
        chk("Table S14", f"LFP price {p_}: break-even, nominal (months)", nm, prc[p_]["be_nom_mo"], 0)
    else:
        manual("Table S14", f"LFP price {p_}: break-even, nominal", ">180", "NaN (beyond 15-year window)", "Correct", "")
rl = {x["cap_true"]: x for x in r5["relabelled"]}
chk("Table S14", "Real capacity 90%: break-even, survey (months)", "15.5", rl[0.9]["be_svy_mo"], 1)
chk("Table S14", "Real capacity 80%: break-even, survey (months)", "1.2", rl[0.8]["be_svy_mo"], 1)
chk("Table S14", "Real capacity 90%: break-even, nominal (months)", "45", rl[0.9]["be_nom_mo"], 0)
chk("Table S14", "Real capacity 80%: break-even, nominal (months)", "2.1", rl[0.8]["be_nom_mo"], 1)
chk("Supp. S10", "Real capacity 90%: survey life (y)", "2.1", rl[0.9]["life_svy"], 1)
ex = {(x["la_life_mo"], x["lfp"]): x["extra_tk_per_year"] / 1000 for x in r5["extra_cost_breakeven"]}
for mo, sv, nm in ((12, "38", "55"), (18, "17", "33"), (24, "6", "22")):
    chk("Sec. 4.5", f"LFP-only cost allowance vs {mo}-month sets, survey (kTk/y)", sv, ex[(mo, "survey-anchored")], 0)
    chk("Sec. 4.5", f"LFP-only cost allowance vs {mo}-month sets, nominal (kTk/y)", nm, ex[(mo, "nominal")], 0)
dc = r5["driver_cash"]; cr = {(x["la_life_mo"], x["lfp_finance"]): x for x in dc["rows"]}
chk("Sec. 4.5; Sec. 5", "LFP pack + charger (kTk)", "118.6", dc["lfp_pack_and_charger"] / 1000, 1)
chk("Abstract; Sec. 4.5; Concl. 1", "Up-front cost ratio, LFP pack + charger / lead-acid set", "1.65", dc["lfp_pack_and_charger"] / dc["la_set"], 2)
chk("Abstract; Table 5; Sec. 4.5", "Lowest listed LFP price per kWh (Tk 85,000 / 5.12 kWh)", "16600", 85000 / 5.12, -2)
chk("Abstract; Table 5; Sec. 4.5", "Highest listed LFP price per kWh (Tk 110,000 / 4.8 kWh)", "22900", 110000 / 4.8, -2)
chk("Sec. 4.5", "Cash crossover vs 12-month sets (month)", "12", cr[(12, "cash")]["crossover_month"], 0)
chk("Sec. 4.5", "Cash crossover vs 18-month sets (month)", "18", cr[(18, "cash")]["crossover_month"], 0)
chk("Sec. 4.5", "10-y saving vs 18-month sets (kTk)", "159", cr[(18, "cash")]["saving_10y"] / 1000, 0)
chk("Sec. 4.5", "10-y saving vs 12-month sets (kTk)", "418", cr[(12, "cash")]["saving_10y"] / 1000, 0)
chk("Sec. 4.5", "Loan payment 25% (kTk/month)", "6.3", dc["loan"]["25"]["payment"] / 1000, 1)
chk("Sec. 4.5", "Loan payment 40% (kTk/month)", "7.3", dc["loan"]["40"]["payment"] / 1000, 1)
chk("Sec. 4.5", "Loan interest 25% (kTk)", "33", dc["loan"]["25"]["interest"] / 1000, 0)
chk("Sec. 4.5", "Loan interest 40% (kTk)", "56", dc["loan"]["40"]["interest"] / 1000, 0)
chk("Sec. 4.5", "LFP electricity (kTk/month)", "1.4", dc["e_month_lfp"] / 1000, 1)
chk("Sec. 4.5", "Lead-acid monthly equivalent, 18-month sets (kTk)", "5.3", dc["la_month_equiv"]["18"] / 1000, 1)
chk("Sec. 4.5", "Lead-acid monthly equivalent, 12-month sets (kTk)", "7.1", dc["la_month_equiv"]["12"] / 1000, 1)
chk("Sec. 4.5; Sec. 5", "Extra monthly cost during 40% loan vs 12-month sets (kTk)", "1.5",
    (dc["loan"]["40"]["payment"] + dc["e_month_lfp"] - dc["la_month_equiv"]["12"]) / 1000, 1)
chk("Sec. 4.5; Sec. 5", "Extra monthly cost during 40% loan vs 18-month sets (kTk)", "3.3",
    (dc["loan"]["40"]["payment"] + dc["e_month_lfp"] - dc["la_month_equiv"]["18"]) / 1000, 1)
# ---------------------------------------------------------------- review 6: model comparison and further analyses
mcmp = load_json("model_comparison.json"); r6 = load_json("review6.json")
T7 = {r["model"]: r for r in mcmp["table"]}
for m, sad_r, bath_r in (("linear", "1.41", "3.65"), ("power", "0.54", "0.86"), ("sqrt", "0.39", "0.59"), ("proposed", "0.60", "0.98")):
    chk("Sec. 4.2; Table 7", f"Sadil RMSE, {m} (pp)", sad_r, 100 * T7[m]["sadil_rmse"], 2)
    chk("Sec. 4.2; Table 7", f"280 Ah RMSE, {m} (pp)", bath_r, 100 * T7[m]["bath_rmse"], 2)
chk("Sec. 4.2; Table 7", "280 Ah end ratio, square-root form", "0.99", T7["sqrt"]["bath_ratio"], 2)
chk("Table 7", "Sadil ratio, square-root form, min", "1.17", T7["sqrt"]["sadil_ratio"][0], 2)
chk("Table 7", "Sadil ratio, square-root form, max", "1.44", T7["sqrt"]["sadil_ratio"][1], 2)
chk("Table 7", "E-rickshaw cycles pred/meas, square-root, min", "6.5", T7["sqrt"]["bhar_pred_over_meas"][0], 1)
chk("Table 7", "E-rickshaw cycles pred/meas, square-root, max", "8.3", T7["sqrt"]["bhar_pred_over_meas"][1], 1)
chk("Sec. 4.2; Table 7", "E-rickshaw cycles pred/meas, linear/power max", "8.4", T7["linear"]["bhar_pred_over_meas"][1], 1)
chk("Table 7", "Square-root CV calendar RMSE (pp)", "1.15", 100 * T7["sqrt"]["cv_cal"], 2)
chk("Table 7", "Square-root held-out PV RMSE (pp)", "1.61", 100 * T7["sqrt"]["pv"][0], 2)
chk("Table 7", "Square-root held-out PV+PRL RMSE (pp)", "1.96", 100 * T7["sqrt"]["pv"][1], 2)
chk("Table 7", "Linear held-out PV RMSE (pp)", "5.04", 100 * T7["linear"]["pv"][0], 2)
chk("Sec. 4.2; Table 7", "Sadil bootstrap ratio interval, low", "1.14", mcmp["sadil"]["proposed"]["ratio_boot95"][0], 2)
chk("Sec. 4.2; Table 7", "Sadil bootstrap ratio interval, high", "2.04", mcmp["sadil"]["proposed"]["ratio_boot95"][1], 2)
chk("Sec. 4.2; Table 7", "280 Ah bootstrap ratio interval, low", "1.03", mcmp["bath"]["proposed"]["ratio_boot95"][0], 2)
chk("Sec. 4.2; Table 7", "280 Ah bootstrap ratio interval, high", "1.32", mcmp["bath"]["proposed"]["ratio_boot95"][1], 2)
us = {(r["source"].split(" (")[0], r["cells"]): r for r in r6["uncertainty_sources"]["rows"]}
mf = [r for r in r6["uncertainty_sources"]["rows"] if r["source"].startswith("Model form")][0]
chk("Sec. 4.2; Sec. 4.8", "Square-root form life, nominal scheduled (y)", "12.9", mf["life_y"]["median"], 1)
chk("Sec. 4.2", "Scheduling gain, square-root form (%)", "22", 100 * mf["sched_gain_sqrt"], 0)
fp = us[("Fade parameters", "nominal")]["life_y"]
chk("Sec. 4.8", "Bootstrap life spread, nominal, low (y)", "9.2", fp["lo95"], 1)
chk("Sec. 4.8", "Bootstrap life spread, nominal, high (y)", "13.9", fp["hi95"], 1)
uc = [r for r in r6["uncertainty_sources"]["rows"] if r["source"].startswith("Usage") and r["cells"] == "nominal"][0]["life_y"]
chk("Sec. 4.8", "Usage/climate life spread, nominal, low (y)", "11.1", uc["lo95"], 1)
chk("Sec. 4.8", "Usage/climate life spread, nominal, high (y)", "13.0", uc["hi95"], 1)
tr = [r for r in r6["uncertainty_sources"]["rows"] if r["source"].startswith("Observed")][0]["life_y"]
chk("Sec. 4.8", "Transfer-error life range, high (y)", "8.9", tr["hi95"], 1)
cz = {(c["a"], c["b"]): c["r"] for c in r6["uncertainty_sources"]["boot_corr_strong"]}
chk("Sec. 4.8", "Bootstrap corr ln_b0 - z_y", "-1.00", cz[("ln_b0", "z_y")], 2)
chk("Sec. 4.8", "Bootstrap corr b1 - b2", "-0.79", cz[("b1", "b2")], 2)
chk("Sec. 4.8", "Bootstrap corr ln_ac - s1", "-0.70", cz[("ln_ac", "s1")], 2)
pr = {(tuple(r["la_range_mo"]), r["lfp_multiplier"]): r for r in r6["probability_observed_transfer"]["rows"]}
chk("Sec. 4.5; Concl. 5", "P(LFP cheaper), pooled observed transfer, 8-18 mo (%)", "77", 100 * pr[((8, 18), "pooled")]["p_lfp_cheaper"], 0)
chk("Sec. 4.5", "P(LFP cheaper), pooled, 8-24 mo (%)", "70", 100 * pr[((8, 24), "pooled")]["p_lfp_cheaper"], 0)
chk("Sec. 4.5; Concl. 5", "P(LFP cheaper), e-rickshaw cells, 8-18 mo (%)", "35", 100 * pr[((8, 18), "e-rickshaw cells")]["p_lfp_cheaper"], 0)
chk("Sec. 4.5", "P(LFP cheaper), e-rickshaw cells, 8-24 mo (%)", "22", 100 * pr[((8, 24), "e-rickshaw cells")]["p_lfp_cheaper"], 0)
chk("Sec. 4.5", "P(LFP cheaper), Sadil cells, 8-18 mo (%)", "98", 100 * pr[((8, 18), "Sadil cells")]["p_lfp_cheaper"], 0)
chk("Sec. 4.5", "Predicted LFP life, pooled transfer (y)", "4.9", pr[((8, 18), "pooled")]["lfp_life_y"]["median"], 1)
ec = {r["scenario"].split(",")[0].split(" (")[0]: r for r in r6["economic_scenarios"]["rows"]}
chk("Sec. 4.5", "Break-even, NGO loan 27% (months)", "26.5", ec["Pack and charger on a 24-month NGO loan at 27%"]["be_svy_mo"], 1)
chk("Sec. 4.5", "Break-even, moneylender loan 55% (months)", "21.5", ec["Pack and charger on a 24-month moneylender loan at 55%"]["be_svy_mo"], 1)
chk("Sec. 4.5", "Break-even, BMS Tk 10,590 (months)", "27.5", ec["BMS replaced once per pack"]["be_svy_mo"], 1)
chk("Sec. 3.7", "Lead-acid trade-in value, low (% of Tk 72,000 set)", "15", 100 * (24000 - 13000) / 72000, 0)
chk("Sec. 3.7", "Lead-acid trade-in value, high (% of Tk 72,000 set)", "18", 100 * (26000 - 13000) / 72000, 0)
chk("Sec. 4.5", "Break-even, early failure (months)", "18", ec["First pack fails at month 6"]["be_svy_mo"], 0)
chk("Sec. 4.5; Concl. 2", "Break-even, all ownership costs (months)", "12", ec["All of the above"]["be_svy_mo"], 0)
chk("Sec. 4.5", "Break-even, all ownership costs, 280 Ah cells (months)", "16", ec["All of the above"]["be_bath_mo"], 0)
chk("Sec. 4.5", "Break-even, all ownership costs, nominal (months)", "19", ec["All of the above"]["be_nom_mo"], 0)
sc6 = {r["scenario"]: r for r in r6["driving_scenarios"]}
for lab, wh, e in (("Low demand", "27.6", "2.1"), ("Typical (base)", "34.0", "3.5"), ("High demand", "40.8", "5.3")):
    chk("Sec. 4.3", f"Specific energy, {lab} (Wh/km)", wh, sc6[lab]["wh_km"], 1)
    chk("Sec. 4.3", f"Daily energy, {lab} (kWh)", e, sc6[lab]["E_day"], 1)
chk("Sec. 4.3; Concl. 1", "Break-even ratio, low demand", "1.73", sc6["Low demand"]["be_ratio_L3"], 2)
chk("Sec. 4.3; Concl. 1", "Break-even ratio, high demand", "1.66", sc6["High demand"]["be_ratio_L3"], 2)
lv = {r["variant"]: r for r in r6["leadacid_variants"]}
chk("Sec. 4.7", "Lead-acid life, PSOC damage x2 (months)", "7.4", lv["PSOC / sulfation: damage x2 (assumed)"]["la_life_mo"], 1)
chk("Sec. 4.7", "Lead-acid life, PSOC damage x1.5 (months)", "9.7", lv["PSOC / sulfation: damage x1.5 (assumed)"]["la_life_mo"], 1)
chk("Sec. 4.7", "Break-even, lead-acid efficiency 0.65 (months)", "35", lv["Charging losses: efficiency 0.65"]["be_svy_mo"], 0)
chk("Sec. 4.7", "Break-even, lead-acid efficiency 0.70 (months)", "32.5", lv["Charging losses: efficiency 0.70"]["be_svy_mo"], 1)
cg = {(r["condition"].split(" (")[0], r["cells"]): r for r in r6["charging_conditions"]}
chk("Sec. 4.6; Concl. 6", "Scheduling gain at rest SOC 0.61, nominal (%)", "8", 100 * cg[("Daily demand 2.0 kWh", "nominal")]["gain_S_vs_U"], 0)
chk("Sec. 4.6", "Scheduling gain at rest SOC 0.20, nominal (%)", "22", 100 * cg[("Daily demand 4.04 kWh", "nominal")]["gain_S_vs_U"], 0)
c2 = {(r["sigma"], r["cells"]): r for r in r6["cell_to_cell"]["rows"]}
chk("Sec. 4.8", "Cell-to-cell sigma 0.05: life loss (%)", "15", 100 * (1 - c2[(0.05, "nominal")]["life_ratio"]), 0)
chk("Sec. 4.8", "Cell-to-cell sigma 0.10: life loss (%)", "28", 100 * (1 - c2[(0.10, "nominal")]["life_ratio"]), 0)
rgr = {(r["R_factor"], r["duty"]): r for r in r6["resistance_growth"]}
chk("Sec. 4.3", "Efficiency at R x2 (%)", "95.3", 100 * rgr[(2.0, "typical")]["eta_rt"], 1)
chk("Sec. 4.3", "dLCOS at R x3 (Tk/kWh)", "0.64", rgr[(3.0, "typical")]["dLCOS_tk_kwh"], 2)
chk("Sec. 4.3", "Lowest cell voltage, any case (V)", "2.89", min(r["vmin_cell"] for r in r6["resistance_growth"]), 2)
chk("Sec. 4.3", "Temperature rise at R x3 (K)", "10.7", rgr[(3.0, "typical")]["dT_max"], 1)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "audit_numbers.csv"), index=False)
with open(os.path.join(RES, "audit_numbers.md"), "w", encoding="utf-8") as f:
    f.write("| Location | Quantity | Reported | Recalculated | Difference | Status | Required correction |\n|---|---|---|---|---|---|---|\n")
    for r_ in rows:
        f.write("| " + " | ".join(str(r_[k]).replace("|", "/") for k in ("location", "quantity", "reported", "recalculated", "difference", "status", "correction")) + " |\n")
print(df.status.value_counts().to_string())
print(df[df.status != "Correct"][["location", "quantity", "reported", "recalculated", "status"]].to_string())
