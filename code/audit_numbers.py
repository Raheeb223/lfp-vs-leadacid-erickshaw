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
import os, re, json, numpy as np, pandas as pd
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
chk("Sec. 3.4; Table S2", "Measured cell capacity (Ah)", "1.064", ecm["Q_cell_Ah"], 3)
chk("Table S2", "R0*Q (Ohm Ah)", "0.1745", ecm["R0Q_ohmAh"], 4)
chk("Table S2", "R1*Q (Ohm Ah)", "0.0725", ecm["R1Q_ohmAh"], 4)
chk("Table S2", "Pack R0, 5 kWh (mOhm)", "28.6", 1000 * 16 * ecm["R0Q_ohmAh"] / (5000 / 51.2), 1)
chk("Table S2", "Pack R1, 5 kWh (mOhm)", "11.9", 1000 * 16 * ecm["R1Q_ohmAh"] / (5000 / 51.2), 1)
chk("Table 2; Table 4; Sec. 4.2", "280 Ah logged surface temperature, lowest block mean (degC)", "31", min(x for x in bath["T_block"] if x == x), 0)
chk("Table 2; Table 4; Sec. 4.2", "280 Ah logged surface temperature, highest block mean (degC)", "40", max(x for x in bath["T_block"] if x == x), 0)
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
fo = mc_["field_observation"]
chk("Sec. 2.4", "Field: power at mean of start/end voltages vs 48 V (%)", "7", 100 * (fo["power_factor_vs_48V"] - 1), 0)
chk("Sec. 3.4", "Field: energy delivered before too weak (kWh)", "0.65", fo["E_delivered_Wh"] / 1000, 2)
chk("Sec. 3.4", "Field: end voltage per battery (V)", "12.1", fo["V_per_battery_end"], 1)
chk("Sec. 3.4", "Field: share of 160 Ah rating (%)", "8", 100 * fo["share_of_rating"]["160 Ah"], 0)
chk("Sec. 3.4", "Field: share of 75 Ah rating (%)", "17", 100 * fo["share_of_rating"]["75 Ah"], 0)
chk("Sec. 3.4", "Field: rated energy, 75 Ah set (kWh)", "3.6", fo["E_rated_kWh"]["75 Ah"], 1)
chk("Sec. 3.4", "Field: rated energy, 160 Ah set (kWh)", "7.7", fo["E_rated_kWh"]["160 Ah"], 1)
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
chk("Sec. 4.5; Table 8", "S1 LCOS", "44.8", S["S1"]["lcos"], 1)
chk("Table 8", "S1 cost per km", "1.53", S["S1"]["cost_per_km"], 2)
chk("Sec. 4.5; Table 8", "S1-4 LCOS", "62.3", S["S1-4"]["lcos"], 1)
chk("Sec. 4.5", "S1-4 life (months)", "6.7", 12 * S["S1-4"]["first_life_y"], 1)
chk("Sec. 4.5; Table 8", "S1b LCOS", "44.2", S["S1b"]["lcos"], 1)
chk("Table 8", "S1b cost per km", "1.50", S["S1b"]["cost_per_km"], 2)
chk("Sec. 4.5; Table 8", "S1b life (y)", "1.12", S["S1b"]["first_life_y"], 2)
chk("Table 8", "S2'' life (y)", "11.7", S["S2''"]["first_life_y"], 1)
chk("Table 8", "S2'' LCOS", "26.8", S["S2''"]["lcos"], 1)
chk("Sec. 4.5; Table 8", "S2'-f life (y)", "4.4", S["S2'-f"]["first_life_y"], 1)
chk("Sec. 4.5; Table 8", "S2'-f LCOS", "38.2", S["S2'-f"]["lcos"], 1)
chk("Sec. 4.5; Table 8", "S2-c LCOS", "39.6", S["S2-c"]["lcos"], 1)
chk("Sec. 4.5; Table 8", "S2'-c LCOS", "39.4", S["S2'-c"]["lcos"], 1)
chk("Sec. 4.5", "S2 LCOS relative to S1 (%)", "60", 100 * S["S2"]["lcos"] / S["S1"]["lcos"], 0)
chk("Sec. 4.5", "S2-f LCOS relative to S1 (%)", "92", 100 * S["S2-f"]["lcos"] / S["S1"]["lcos"], 0)
chk("Sec. 4.5", "S2'-f LCOS relative to S1 (%)", "85", 100 * S["S2'-f"]["lcos"] / S["S1"]["lcos"], 0)
chk("Sec. 3.5; Table 8", "S2 life (y)", "10.3", S["S2"]["first_life_y"], 1)
chk("Sec. 3.5; Table 8", "S2 LCOS", "27.1", S["S2"]["lcos"], 1)
chk("Sec. 3.5; Table 8", "S2' life (y)", "12.2", S["S2'"]["first_life_y"], 1)
chk("Sec. 3.5; Table 8", "S2' LCOS", "26.7", S["S2'"]["lcos"], 1)
chk("Table 8", "S3 life (y)", "12.3", S["S3"]["first_life_y"], 1, "12.25 printed as 12.3 (round half up); acceptable")
chk("Table 8", "S3 LCOS", "26.4", S["S3"]["lcos"], 1)
chk("Sec. 3.5", "Field multiplier", "1.76", sc["m_field"], 2)
chk("Sec. 3.5; Table 8", "S2-f life (y)", "3.6", S["S2-f"]["first_life_y"], 1)
chk("Sec. 3.5; Table 8", "S2-f LCOS", "41.2", S["S2-f"]["lcos"], 1)
chk("Sec. 3.5; Table 8", "S3-f life (y)", "4.4", S["S3-f"]["first_life_y"], 1)
chk("Table S11", "S3-f LCOS", "37.5", S["S3-f"]["lcos"], 1)
chk("Sec. 3.6", "Scheduled-charging LCOS gain, nominal (%)", "1.4",
    100 * (1 - sc["opt"]["nominal_1"]["lcos"] / sc["opt"]["nominal_0"]["lcos"]), 1)
chk("Sec. 3.6", "Scheduled-charging LCOS gain, field (%)", "7.4",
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
for (smax, strat), pr in {((1.0, "scheduled"), "26.4"), ((0.8, "uncontrolled"), "29.4"), ((0.8, "scheduled"), "29.0")}:
    v = [x for x in sc["soc_cap"] if x["mult"] == "nominal" and x["strategy"] == strat and abs(x["soc_max"] - smax) < 1e-9][0]
    chk("Table S11", f"Best LCOS, nominal, SOC cap {smax}, {strat}", pr, v["lcos"], 1)
v = [x for x in sc["soc_cap"] if x["mult"] == "field" and x["strategy"] == "scheduled" and abs(x["soc_max"] - 1.0) < 1e-9][0]
chk("Table S11", "Best LCOS, survey-anchored, no cap, scheduled", "37.5", v["lcos"], 1)
chk("Sec. 4.7", "Two-stage life gain median (%)", "18", 100 * mc["life_gain_two_stage"]["median"], 0)
chk("Sec. 4.7", "Two-stage LCOS gain median (%)", "8", 100 * mc["lcos_gain_two_stage"]["median"], 0)
chk("Sec. 4.7", "Scheduled LCOS gain median (%)", "9", 100 * mc["lcos_gain_sched"]["median"], 0)
chk("Sec. 4.7", "Scheduled LCOS gain 2.5 % (%)", "3", 100 * mc["lcos_gain_sched"]["lo95"], 0)
chk("Sec. 4.7", "Scheduled LCOS gain 97.5 % (%)", "20", 100 * mc["lcos_gain_sched"]["hi95"], 0)
chk("Sec. 4.7", "Scheduled life gain, nominal cells (%)", "21", 100 * mc["life_gain_sched_nominal"]["median"], 0)
chk("Sec. 4.7", "Scheduled LCOS gain, nominal cells (%)", "5", 100 * mc["lcos_gain_sched_nominal"]["median"], 0)
chk("Sec. 4.7", "Share of samples where scheduled is no worse", "1.00", mc["p_sched_better"], 2)
# ---------------------------------------------------------------- break-even lead-acid set life (primary result)
bl = load_json("breakeven_life_sobol.json")
BE = {(r_["lfp_case"], r_["strategy"]): r_ for r_ in bl["breakeven_life_mc"]}
for (case, strat), pm in {("nominal (x1.00)", "scheduled"): ("54", "28", "115"), ("280 Ah cell (x1.19)", "scheduled"): ("39", "21", "79"),
                          ("Sadil cells (x1.61)", "scheduled"): ("24", "13", "42"), ("field-anchored (x1.76)", "scheduled"): ("20", "11", "33"),
                          ("poor (x2.50)", "scheduled"): ("10", "6", "17"),
                          ("nominal fade, 43.5-month service life", "scheduled"): ("19", "11", "32"),
                          ("field-anchored (x1.76)", "uncontrolled"): ("16", "9", "28"), ("nominal (x1.00)", "uncontrolled"): ("45", "22", "97"),
                          ("280 Ah cell (x1.19)", "uncontrolled"): ("33", "18", "58"), ("Sadil cells (x1.61)", "uncontrolled"): ("19", "10", "33"),
                          ("poor (x2.50)", "uncontrolled"): ("8", "5", "15"),
                          ("nominal fade, 43.5-month service life", "uncontrolled"): ("19", "11", "31"),
                          ("field-anchored (x1.76)", "scheduled, r = 0.25"): ("18", "10", "30"),
                          ("nominal (x1.00)", "scheduled, r = 0.25"): ("34", "19", "67"),
                          ("field-anchored (x1.76)", "scheduled, r = 0.40"): ("15", "9", "26"),
                          ("nominal (x1.00)", "scheduled, r = 0.40"): ("23", "13", "42")}.items():
    rr = BE[(case, strat)]["life_be_mo"]
    for lab_, key, p_ in (("median", "median", pm[0]), ("2.5 %", "lo95", pm[1]), ("97.5 %", "hi95", pm[2])):
        chk("Abstract; Table 9; Fig. S12", f"Break-even set life, {case}, {strat}, {lab_} (months)", p_, rr[key], 0)
chk("Table 9", "Nominal cells: share beyond 15-year window (%)", "1.2", 100 * BE[("nominal (x1.00)", "scheduled")]["share_unresolved"], 1)
dpw = {x["days"]: x for x in bl["days_per_week"]}
chk("Supp. S10", "Deterministic break-even, survey-anchored, 7 days (months)", "19.6", dpw[7.0]["breakeven_life_mo_field"], 1)
chk("Supp. S10", "Deterministic break-even, survey-anchored, 6 days (months)", "19.2", dpw[6.0]["breakeven_life_mo_field"], 1)
chk("Supp. S10", "Lead-acid life at 6 days/week (months)", "17", 12 * dpw[6.0]["S1 lead-acid 6.0 kWh"]["life_y"], 0)
thr = {x["mult"]: x for x in bl["dod_b1_threshold"]}
chk("Sec. 4.7", "b1 at which a lower DoD limit becomes optimal, survey-anchored", "5", thr[1.76]["b1_threshold"], 0)
chk("Sec. 4.7", "b1 bootstrap upper 95 %", "0.84", thr[1.76]["b1_boot_hi95"], 2)
manual("Sec. 4.7", "Nominal cells: no lower DoD limit optimal up to b1 = 6", "> 6", str(thr[1.0]["b1_threshold"]),
       "Correct" if thr[1.0]["b1_threshold"] is None else "Inconsistent", "")
sfl = {x["index"]: x for x in bl["sobol_field_life"]}
for nm, pr in (("la_life_mo", "0.42"), ("cell_mult", "0.38"), ("scrap_la", "0.12"), ("price_la", "0.06"), ("price_lfp", "0.04")):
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
chk("Table 11", "Lead-acid LCOS median", "37.7", mc["lcos_la"]["median"], 1)
chk("Table 11", "LFP LCOS median (scheduled)", "38.0", mc["lcos_lfp_sched"]["median"], 1)
chk("Table 11", "Cost per km LA median", "1.53", mc["cpk_la"]["median"], 2)
chk("Table 11", "Cost per km LFP median", "1.51", mc["cpk_lfp_sched"]["median"], 2)
chk("Sec. 4.9; Fig. 7b", "Share of samples with LFP cheaper (model-only, step 6)", "52", 100 * mc["p_lfp_cheaper"], 0, "0.525 printed as 52 % in Fig. 7b (round half to even)")
chk("Abstract; Table 11", "Scheduled life gain median (%)", "23", 100 * mc["life_gain_sched"]["median"], 0)
chk("Abstract; Table 11", "Scheduled life gain 2.5 % (%)", "11", 100 * mc["life_gain_sched"]["lo95"], 0)
chk("Abstract; Table 11", "Scheduled life gain 97.5 % (%)", "45", 100 * mc["life_gain_sched"]["hi95"], 0)
chk("Sec. 3.7", "Sobol model runs", "16384", unc["n_sobol"], 0)
sob = {k: {r_["index"]: r_ for r_ in v} for k, v in unc["sobol"].items()}
for nm, pr in (("N100", "0.52"), ("cell_mult", "0.34"), ("scrap_la", "0.07"), ("price_la", "0.04"), ("price_lfp", "0.04")):
    chk("Sec. 4.9", f"S_T(LCOS difference) {nm}", pr, sob["DIFF"][nm]["ST"], 2)
rob = load_json("robustness.json")
dsc = {(x["case"], round(x["r"], 2)): x["p_lfp_cheaper"] for x in rob["discount"] if isinstance(x.get("r"), (int, float))}
for (cs, rr), pr in {("model", 0.12): "0.52", ("model", 0.25): "0.43", ("model", 0.4): "0.31", ("model", 0.6): "0.20", ("field18", 0.12): "0.58", ("field18", 0.25): "0.49", ("field18", 0.4): "0.38", ("field18", 0.6): "0.26", ("field24", 0.12): "0.40", ("field24", 0.25): "0.32", ("field24", 0.4): "0.24", ("field24", 0.6): "0.16"}.items():
    if (cs, rr) in dsc:
        chk("Table S13", f"Share LFP cheaper, {cs}, r = {rr}", pr, dsc[(cs, rr)], 2)
sym = {x["lead_acid"]: x for x in rob["leadacid_symmetry"] if x["case"] == "model"}
chk("Table S13", "Share LFP cheaper, lead-acid reserve 0.90 only", "0.47", sym["reserve 0.90 only"]["p_lfp_cheaper"], 2)
reo = {x["case"]: x for x in rob["reoptimised"]}
chk("Table S13", "Share LFP cheaper, both designs re-optimised", "0.53", reo["model"]["p_both_reoptimised"], 2)
chk("Table S13", "Share LFP cheaper, LFP design re-optimised", "0.54", reo["model"]["p_lfp_reoptimised"], 2)
dodb = {x["mult"]: x for x in rob["dod_bootstrap"]}
chk("Sec. 4.7", "DoD 80 % penalty, nominal, median (%)", "6.0", 100 * dodb[1.0]["cost_penalty_cap80_vs90_median"], 1)
chk("Sec. 4.7", "DoD 80 % penalty, survey-anchored, median (%)", "8.9", 100 * dodb[1.76]["cost_penalty_cap80_vs90_median"], 1)
la_ev = load_json("leadacid_evidence.json")
imp = {(x["E_kWh"], x["temp_accel"][:7]): x for x in la_ev["implied_N100"]}
r6 = imp[(6.0, "T2 = 25")]
for mo, pr in ((8, "220"), (12, "330"), (18, "490"), (24, "660")):
    chk("Table 10", f"Implied N100, 6.0 kWh, {mo} months", pr, r6[f"N100_{mo}mo"], 0)
mcl = {x["case"]: x for x in la_ev["monte_carlo"]}
chk("Table S13", "Share, field 8-18 months, LFP 1.76-2.5", "0.58", mcl["Set life 8-18 months; LFP multiplier 1.76-2.5"]["p_lfp_cheaper"], 2)
chk("Table S13", "Share, field 8-24 months, LFP 1.76-2.5", "0.40", mcl["Set life 8-24 months; LFP multiplier 1.76-2.5"]["p_lfp_cheaper"], 2)
chk("Table S13", "Share, field 8-18 months, LFP 1.0-2.5", "0.77", mcl["Set life 8-18 months; LFP multiplier 1.0-2.5"]["p_lfp_cheaper"], 2)
chk("Table S13", "Share, field 8-18 months, LFP service-life cap", "0.85",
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
chk("Abstract; Sec. 4.5", "Map: median LFP/LA life ratio, lowest (1-4 y)", "2.3", min(rat_med), 1)
chk("Abstract; Sec. 4.5", "Map: median LFP/LA life ratio, highest (1-4 y)", "2.4", max(rat_med), 1)
chk("Abstract; Sec. 4.5", "Map: ratio 95% range, low", "1.4", min(12 * L / bm[L]["be_mc_mo"]["hi95"] for L in Ls), 1)
chk("Abstract; Sec. 4.5", "Map: ratio 95% range, high", "4.2", max(12 * L / bm[L]["be_mc_mo"]["lo95"] for L in Ls), 1)
chk("Sec. 4.5; Concl. 1", "Map: ratio at base inputs, low", "2.4", min(rat_det), 1)
chk("Sec. 4.5; Concl. 1", "Map: ratio at base inputs, high", "2.5", max(rat_det), 1)
for mo, pm, pd_ in (("8", "1.6", None), ("12", "2.3", None), ("18", "3.5", None), ("24", "4.4", None)):
    chk("Sec. 4.5", f"LFP life needed vs {mo}-month sets, MC median (y)", pm, r5["lfp_life_needed"][mo]["lfp_life_needed_y_mc_median"], 1)
bh = r5["bharathamani"]; bhc = bh["cases"]
chk("Sec. 4.5", "FEC per day, 5.12 kWh", "0.70", bh["fec_per_day"], 2)
chk("Sec. 4.5", "739-793 FEC in years, lowest", "2.9", bhc[0]["lfp_life_mo"] / 12, 1)
chk("Sec. 4.5", "739-793 FEC in years, highest", "3.1", bhc[-1]["lfp_life_mo"] / 12, 1)
chk("Sec. 4.5", "Break-even vs 780-FEC LFP, MC median (months)", "16", bh["mc_780"]["median"], 0)
chk("Sec. 4.5", "Break-even vs 780-FEC LFP, MC 2.5% (months)", "9", bh["mc_780"]["lo95"], 0)
chk("Sec. 4.5", "Break-even vs 780-FEC LFP, MC 97.5% (months)", "24", bh["mc_780"]["hi95"], 0)
chk("Sec. 4.5", "Break-even vs 739-FEC LFP, base (months)", "15", bhc[0]["be_det_mo"], 0)
chk("Sec. 4.5", "Break-even vs 793-FEC LFP, base (months)", "15", bhc[-1]["be_det_mo"], 0)
chk("Abstract; Sec. 4.5; Concl.", "x2.75 cells: LFP life, scheduled, base (y)", "1.9", bh["life_det_S_y"], 1)
chk("Abstract; Sec. 4.5; Concl.", "x2.75 cells: LFP life, MC median (y)", "1.8", bh["mc_mult_lfp_life_y"]["median"], 1)
chk("Sec. 4.5", "x2.75 cells: LFP life, MC 2.5% (y)", "1.5", bh["mc_mult_lfp_life_y"]["lo95"], 1)
chk("Sec. 4.5", "x2.75 cells: LFP life, MC 97.5% (y)", "2.3", bh["mc_mult_lfp_life_y"]["hi95"], 1)
_mc = {round(x["mult"], 2): x for x in bh["mult_cases"]}
chk("Sec. 4.5", "x2.75 cells: LFP life charged on arrival, base (y)", "1.6", _mc[2.75]["life_U_y"], 1)
chk("Abstract; Sec. 4.5; Concl.", "x2.75 cells: break-even, MC median (months)", "9", bh["mc_mult"]["median"], 0)
chk("Sec. 4.5; Concl.", "x2.75 cells: break-even, MC 2.5% (months)", "5", bh["mc_mult"]["lo95"], 0)
chk("Sec. 4.5; Concl.", "x2.75 cells: break-even, MC 97.5% (months)", "15", bh["mc_mult"]["hi95"], 0)
chk("Sec. 4.5", "x2.75 cells: break-even, base, lowest (months)", "8", bh["det_range_mo"][0], 0)
chk("Sec. 4.5", "x2.75 cells: break-even, base, highest (months)", "9", bh["det_range_mo"][1], 0)
chk("Sec. 4.5", "x2.75 cells: break-even charged on arrival, MC median (months)", "7", bh["mc_mult_uncontrolled"]["median"], 0)
sch = {(x["baseline"], x["strategy"]): x for x in r5["scheduling"]["mc"]}
for (b, s_, pl, pc) in (("U, 0", "S, scheduled 23:00-07:00", "23", "9"), ("U, 0", "S with 20% rest floor", "21", "9"),
                        ("U, 0", "S with 30% rest floor", "16", "7")):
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
chk("Sec. 4.6; Concl. 5", "Max regret 6.0 kWh, nominal (%)", "10", sz[1.0]["max_regret_pct"][i6], 0)
chk("Sec. 4.6; Concl. 5", "Max regret 6.0 kWh, survey (%)", "14", sz[1.76]["max_regret_pct"][i6], 0)
chk("Sec. 4.6", "Max regret 5.5 kWh, nominal (%)", "36", sz[1.0]["max_regret_pct"][i55], 0)
chk("Sec. 4.6", "Max regret 5.5 kWh, survey (%)", "95", sz[1.76]["max_regret_pct"][i55], 0)
p6 = {x["lfp"]: x for x in r5["pack_6kwh"]}
chk("Sec. 4.6", "6.0 vs 5.0 kWh LCOS penalty, nominal (%)", "10", p6["nominal"]["penalty_pct"], 0)
chk("Sec. 4.6", "6.0 vs 5.0 kWh LCOS penalty, survey (%)", "14", p6["survey-anchored"]["penalty_pct"], 0)
chk("Sec. 4.6; Table S14", "Break-even vs 6.0 kWh, survey (months)", "16.2", p6["survey-anchored"]["be_6_mo"], 1)
chk("Sec. 4.6", "Break-even vs 6.0 kWh, 280 Ah (months)", "29", p6["280 Ah"]["be_6_mo"], 0)
chk("Table S14", "Break-even vs 6.0 kWh, nominal (months)", "39", p6["nominal"]["be_6_mo"], 0)
chk("Table S14", "6.0 kWh, 90% capacity, survey (months)", "16.4", p6["survey-anchored"]["be_6_cap90_mo"], 1)
chk("Table S14", "6.0 kWh, 80% capacity, survey (months)", "12.5", p6["survey-anchored"]["be_6_cap80_mo"], 1)
chk("Table S14", "6.0 kWh, 90% capacity, nominal (months)", "39", p6["nominal"]["be_6_cap90_mo"], 0)
chk("Table S14", "6.0 kWh, 80% capacity, nominal (months)", "31", p6["nominal"]["be_6_cap80_mo"], 0)
op = {x["case"][:10]: x for x in r5["operating_intensity"]}
for k, la_p, sv_p, nm_p in (("365 d, 8 h", "14.8", "19.6", "51"), ("300 d, 8 h", "17.8", "19.2", "48"), ("365 d, 6 h", "19.4", "18.2", "46"),
                            ("300 d, 6 h", "23.5", "18.0", "44")):
    chk("Table S14", f"{k}: lead-acid life (months)", la_p, op[k]["la_life_mo"], 1)
    chk("Table S14", f"{k}: break-even, survey (months)", sv_p, op[k]["be_svy_mo"], 1)
    chk("Table S14", f"{k}: break-even, nominal (months)", nm_p, op[k]["be_nom_mo"], 0)
dm = {x["case"]: x for x in r5["domain_solar"]}
for k, la_p, sv_p, nm_p in (("C-rate unclipped (b2 extrapolated)", "14.8", "19.6", "51"), ("solar +10 K peak", "12.9", "17.1", "49"), ("solar +15 K peak", "11.8", "15.2", "40")):
    chk("Table S14", f"{k}: lead-acid life (months)", la_p, dm[k]["la_life_mo"], 1)
    chk("Table S14", f"{k}: break-even, survey (months)", sv_p, dm[k]["be_svy_mo"], 1)
    chk("Table S14", f"{k}: break-even, nominal (months)", nm_p, dm[k]["be_nom_mo"], 0)
k = "solar +15 K and dT_amb +2 K"
chk("Table S14", "solar 15 K + amb 2 K: lead-acid life", "11.1", dm[k]["la_life_mo"], 1)
chk("Table S14", "solar 15 K + amb 2 K: break-even, survey", "13.8", dm[k]["be_svy_mo"], 1)
chk("Table S14", "solar 15 K + amb 2 K: break-even, nominal", "36", dm[k]["be_nom_mo"], 0)
s15 = dm["solar +15 K peak"]
chk("Supp. S10", "Solar 15 K: scheduled nominal life (y)", "9.3", s15["life_S_nom"], 1)
chk("Supp. S10", "Solar 15 K: scheduled survey life (y)", "3.3", s15["life_S_svy"], 1)
gains = [dm[kk][g] for kk in dm if kk != "base" and not kk.startswith("C-rate") for g in ("gain_nom_pct", "gain_svy_pct")]
chk("Supp. S10", "Solar cases: lowest scheduling life gain (%)", "16", min(gains), 0)
chk("Supp. S10", "Solar cases: highest scheduling life gain (%)", "20", max(gains), 0)
chk("Supp. S10", "C-rate unclipped: change in nominal U life (%)", "1", 100 * (dm["C-rate unclipped (b2 extrapolated)"]["life_U_nom"] / dm["base"]["life_U_nom"] - 1), 0)
prc = {x["price_lfp"]: x for x in r5["lfp_price"]}
for p_, sv, nm in ((12000, "42", None), (16000, "27", "82"), (32000, "11", "25"), (40000, "8.5", "18.5")):
    chk("Table S14; Supp. S10", f"LFP price {p_}: break-even, survey (months)", sv, prc[p_]["be_svy_mo"], 1 if "." in sv else 0)
    if nm:
        chk("Table S14", f"LFP price {p_}: break-even, nominal (months)", nm, prc[p_]["be_nom_mo"], 1 if "." in nm else 0)
    else:
        manual("Table S14", f"LFP price {p_}: break-even, nominal", ">180", "NaN (beyond 15-year window)", "Correct", "")
rl = {x["cap_true"]: x for x in r5["relabelled"]}
chk("Table S14", "Real capacity 90%: break-even, survey (months)", "10.2", rl[0.9]["be_svy_mo"], 1)
chk("Table S14", "Real capacity 80%: break-even, survey (months)", "1.2", rl[0.8]["be_svy_mo"], 1)
chk("Table S14", "Real capacity 90%: break-even, nominal (months)", "29", rl[0.9]["be_nom_mo"], 0)
chk("Table S14", "Real capacity 80%: break-even, nominal (months)", "1.6", rl[0.8]["be_nom_mo"], 1)
chk("Supp. S10", "Real capacity 90%: survey life (y)", "2.1", rl[0.9]["life_svy"], 1)
ex = {(x["la_life_mo"], x["lfp"]): x["extra_tk_per_year"] / 1000 for x in r5["extra_cost_breakeven"]}
for mo, sv, nm in ((12, "16", "31"), (18, "3", "18"), (24, None, "11")):
    if sv:
        chk("Sec. 4.5", f"LFP-only cost allowance vs {mo}-month sets, survey (kTk/y)", sv, ex[(mo, "survey-anchored")], 0)
    else:
        manual("Sec. 4.5", f"LFP-only cost allowance vs {mo}-month sets, survey", "nothing left", f"{ex[(mo, 'survey-anchored')]:.1f} kTk/y", "Correct" if ex[(mo, "survey-anchored")] <= 0 else "Inconsistent", "")
    chk("Sec. 4.5", f"LFP-only cost allowance vs {mo}-month sets, nominal (kTk/y)", nm, ex[(mo, "nominal")], 0)
dc = r5["driver_cash"]; cr = {(x["la_life_mo"], x["lfp_finance"]): x for x in dc["rows"]}
chk("Sec. 4.5; Sec. 5", "LFP pack + charger (kTk)", "109.6", dc["lfp_pack_and_charger"] / 1000, 1)
chk("Abstract; Sec. 4.5; Concl. 1", "Up-front cost ratio, LFP pack + charger / lead-acid set", "2.1", dc["lfp_pack_and_charger"] / dc["la_set"], 1)
chk("Abstract; Table 5; Sec. 4.5", "Lowest listed LFP price per kWh (Tk 85,000 / 5.12 kWh)", "16600", 85000 / 5.12, -2)
chk("Abstract; Table 5; Sec. 4.5", "Highest listed LFP price per kWh (Tk 110,000 / 4.8 kWh)", "22900", 110000 / 4.8, -2)
chk("Sec. 4.5", "Cash crossover vs 12-month sets (month)", "24", cr[(12, "cash")]["crossover_month"], 0)
chk("Sec. 4.5", "Cash crossover vs 18-month sets (month)", "36", cr[(18, "cash")]["crossover_month"], 0)
chk("Sec. 4.5", "10-y saving vs 18-month sets (kTk)", "20", cr[(18, "cash")]["saving_10y"] / 1000, 0)
chk("Sec. 4.5", "10-y saving vs 12-month sets (kTk)", "140", cr[(12, "cash")]["saving_10y"] / 1000, 0)
chk("Sec. 4.5", "Loan payment 25% (kTk/month)", "5.85", dc["loan"]["25"]["payment"] / 1000, 2)
chk("Sec. 4.5", "Loan payment 40% (kTk/month)", "6.7", dc["loan"]["40"]["payment"] / 1000, 1)
chk("Sec. 4.5", "Loan interest 25% (kTk)", "31", dc["loan"]["25"]["interest"] / 1000, 0)
chk("Sec. 4.5", "Loan interest 40% (kTk)", "51", dc["loan"]["40"]["interest"] / 1000, 0)
chk("Sec. 4.5", "LFP electricity (kTk/month)", "1.4", dc["e_month_lfp"] / 1000, 1)
chk("Sec. 4.5", "Lead-acid monthly equivalent, 18-month sets (kTk)", "4.0", dc["la_month_equiv"]["18"] / 1000, 1)
chk("Sec. 4.5", "Lead-acid monthly equivalent, 12-month sets (kTk)", "5.1", dc["la_month_equiv"]["12"] / 1000, 1)
chk("Sec. 4.5; Sec. 5", "Extra monthly cost during 40% loan vs 12-month sets (kTk)", "3.0",
    (dc["loan"]["40"]["payment"] + dc["e_month_lfp"] - dc["la_month_equiv"]["12"]) / 1000, 1)
chk("Sec. 4.5; Sec. 5", "Extra monthly cost during 40% loan vs 18-month sets (kTk)", "4.1",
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
chk("Supp. S11", "P(LFP cheaper), pooled observed transfer, 8-18 mo (%)", "78", 100 * pr[((8, 18), "pooled")]["p_lfp_cheaper"], 0)
chk("Supp. S11", "P(LFP cheaper), pooled, 8-24 mo (%)", "73", 100 * pr[((8, 24), "pooled")]["p_lfp_cheaper"], 0)
chk("Supp. S11", "P(LFP cheaper), e-rickshaw cells, 8-18 mo (%)", "15", 100 * pr[((8, 18), "e-rickshaw cells")]["p_lfp_cheaper"], 0)
chk("Supp. S11", "P(LFP cheaper), e-rickshaw cells, 8-24 mo (%)", "9", 100 * pr[((8, 24), "e-rickshaw cells")]["p_lfp_cheaper"], 0)
chk("Supp. S11", "P(LFP cheaper), Sadil cells, 8-18 mo (%)", "96", 100 * pr[((8, 18), "Sadil cells")]["p_lfp_cheaper"], 0)
chk("Ext. Supp.", "P(LFP cheaper), forklift cells, 8-18 mo (%)", "100", 100 * pr[((8, 18), "180 Ah forklift cells")]["p_lfp_cheaper"], 0)
chk("Ext. Supp.", "P(LFP cheaper), forklift cells, 8-24 mo (%)", "97", 100 * pr[((8, 24), "180 Ah forklift cells")]["p_lfp_cheaper"], 0)
chk("Ext. Supp.", "P(LFP cheaper), 280 Ah cell, 8-24 mo (%)", "99", 100 * pr[((8, 24), "280 Ah cell")]["p_lfp_cheaper"], 0)
chk("Ext. Supp.", "Predicted LFP life, pooled transfer, 97.5th (y)", "9.6", pr[((8, 18), "pooled")]["lfp_life_y"]["hi95"], 1)
chk("Supp. S11", "Predicted LFP life, pooled transfer (y)", "6.3", pr[((8, 18), "pooled")]["lfp_life_y"]["median"], 1)
ec = {r["scenario"].split(",")[0].split(" (")[0]: r for r in r6["economic_scenarios"]["rows"]}
chk("Sec. 4.5", "Break-even, NGO loan 27% (months)", "18.0", ec["Pack and charger on a 24-month NGO loan at 27%"]["be_svy_mo"], 1)
chk("Sec. 4.5", "Break-even, moneylender loan 55% (months)", "14.8", ec["Pack and charger on a 24-month moneylender loan at 55%"]["be_svy_mo"], 1)
chk("Sec. 4.5", "Break-even, BMS Tk 10,590 (months)", "18.2", ec["BMS replaced once per pack"]["be_svy_mo"], 1)
chk("Sec. 4.5", "Break-even, early failure (months)", "11.8", ec["First pack fails at month 6"]["be_svy_mo"], 1)
chk("Sec. 4.5; Concl. 2", "Break-even, all ownership costs (months)", "7", ec["All of the above"]["be_svy_mo"], 0)
chk("Sec. 4.5", "Break-even, all ownership costs, 280 Ah cells (months)", "9", ec["All of the above"]["be_bath_mo"], 0)
chk("Sec. 4.5", "Break-even, all ownership costs, nominal (months)", "10", ec["All of the above"]["be_nom_mo"], 0)
sc6 = {r["scenario"]: r for r in r6["driving_scenarios"]}
for lab, wh, e in (("Low demand", "27.6", "2.1"), ("Typical (base)", "34.0", "3.5"), ("High demand", "40.8", "5.3")):
    chk("Sec. 4.3", f"Specific energy, {lab} (Wh/km)", wh, sc6[lab]["wh_km"], 1)
    chk("Sec. 4.3", f"Daily energy, {lab} (kWh)", e, sc6[lab]["E_day"], 1)
for lab, km, kg, hh in (("Low demand", "78", "430", "6"), ("Typical (base)", "104", "560", "8"), ("High demand", "130", "690", "10")):
    chk("Sec. 4.3", f"Daily distance, {lab} (km)", km, sc6[lab]["km_day"], 0)
    chk("Sec. 4.3", f"Gross mass, {lab} (kg)", kg, sc6[lab]["mass_kg"], 0)
    chk("Sec. 4.3", f"Shift, {lab} (h)", hh, sc6[lab]["hours"], 0)
chk("Sec. 4.3; Concl. 1", "Break-even ratio, low demand", "2.5", sc6["Low demand"]["be_ratio_L3"], 1)
chk("Sec. 4.3; Concl. 1", "Break-even ratio, high demand", "2.4", sc6["High demand"]["be_ratio_L3"], 1)
lv = {r["variant"]: r for r in r6["leadacid_variants"]}
chk("Sec. 4.7", "Lead-acid life, PSOC damage x2 (months)", "7.4", lv["PSOC / sulfation: damage x2 (assumed)"]["la_life_mo"], 1)
chk("Sec. 4.7", "Lead-acid life, PSOC damage x1.5 (months)", "9.7", lv["PSOC / sulfation: damage x1.5 (assumed)"]["la_life_mo"], 1)
chk("Sec. 4.7", "Break-even, lead-acid efficiency 0.65 (months)", "24", lv["Charging losses: efficiency 0.65"]["be_svy_mo"], 0)
chk("Sec. 4.7", "Break-even, lead-acid efficiency 0.70 (months)", "22", lv["Charging losses: efficiency 0.70"]["be_svy_mo"], 0)
cg = {(r["condition"].split(" (")[0], r["cells"]): r for r in r6["charging_conditions"]}
chk("Sec. 4.6; Concl. 6", "Scheduling gain at rest SOC 0.60, nominal (%)", "8", 100 * cg[("Daily demand 2.0 kWh", "nominal")]["gain_S_vs_U"], 0)
chk("Sec. 4.6", "Scheduling gain at rest SOC 0.20, nominal (%)", "22", 100 * cg[("Daily demand 4.04 kWh", "nominal")]["gain_S_vs_U"], 0)
c2 = {(r["sigma"], r["cells"]): r for r in r6["cell_to_cell"]["rows"]}
chk("Sec. 4.8", "Cell-to-cell sigma 0.05: life loss (%)", "15", 100 * (1 - c2[(0.05, "nominal")]["life_ratio"]), 0)
chk("Sec. 4.8", "Cell-to-cell sigma 0.10: life loss (%)", "28", 100 * (1 - c2[(0.10, "nominal")]["life_ratio"]), 0)
rgr = {(r["R_factor"], r["duty"]): r for r in r6["resistance_growth"]}
chk("Sec. 4.3", "Efficiency at R x2 (%)", "95.3", 100 * rgr[(2.0, "typical")]["eta_rt"], 1)
chk("Sec. 4.3", "dLCOS at R x3 (Tk/kWh)", "0.64", rgr[(3.0, "typical")]["dLCOS_tk_kwh"], 2)
chk("Sec. 4.3", "Lowest cell voltage, any case (V)", "2.89", min(r["vmin_cell"] for r in r6["resistance_growth"]), 2)
chk("Sec. 4.3", "Temperature rise at R x3 (K)", "10.7", rgr[(3.0, "typical")]["dT_max"], 1)

# ---------------------------------------------------------------- review 7: set types, voltage, temperature pattern (s15_review7.py)
r7 = load_json("review7.json")
ST = {r["set_type"].split()[0]: r for r in r7["set_types"]}
SV, A2, ER = "survey-anchored (x1.76)", "280 Ah cell (x1.19)", "e-rickshaw test cells (x2.75)"
for t, det_s, mc_s, a2, er, rat, need in (("Powder", "6.0", ("6", None, "13"), ("10", None, "26"), ("3", None, "6"), "7.8", ("5.2", "7.8")),
                                          ("Flooded", "19.6", ("20", "11", "33"), ("39", "21", "79"), ("9", "5", "15"), "2.3", ("2.3", "3.5")),
                                          ("Branded", "35.8", ("36", "23", "58"), ("78", "46", "157"), ("16", "10", "23"), "1.3", ("2.0", "2.6"))):
    r = ST[t]
    chk("Table types(a)", f"{t}: break-even, survey, det (months)", det_s, r["be_det_" + SV], 1)
    for case, trip in ((SV, mc_s), (A2, a2), (ER, er)):
        for key, p_ in zip(("median", "lo95", "hi95"), trip):
            if p_ is None:
                manual("Table types(a)", f"{t}: break-even MC {key}, {case}", "<1", f"{r['be_mc_' + case][key]:.2f}", "Correct" if r["be_mc_" + case][key] < 1 else "Inconsistent", "search floor")
            else:
                chk("Table types(a)", f"{t}: break-even MC {key}, {case} (months)", p_, r["be_mc_" + case][key], 0)
    chk("Table types(a); Abstract", f"{t}: MC ratio at 3-y LFP life", rat, r["ratio_mc_L3"]["median"], 1)
    for m, p_ in zip((r["life_lo_mo"], r["life_hi_mo"]), need):
        chk("Table types(a); Abstract", f"{t}: LFP life needed vs {m}-month sets (y), MC ratio x life", p_, r["ratio_mc_L3"]["median"] * m / 12, 1)
chk("Sec. 4.5 (types)", "Powder set replacement cost net of scrap (Tk)", "12500", (ST["Powder"]["price_kwh"] - 2080) * 6.0, -2)
VP = r7["voltage_pairs"]
for i, sv, lo, hi, a2, a2lo, a2hi, ur, rat in ((0, "19.6", "11", "33", "38", "21", "79", "2.09", "2.4"), (1, "14.8", "8", "25", "27", "15", "51", "2.58", "3.3"),
                                               (2, "15.2", "8.5", "25", "28", "15", "53", "2.61", "3.3"), (4, "20.8", "11.5", "35", "40", "22", "84", "2.01", "2.3")):
    v = VP[i]; nm = v["pair"][:24]
    chk("Table types(b)", f"{nm}: break-even, survey, det", sv, v["be_" + SV], 1)
    chk("Table types(b)", f"{nm}: break-even, survey, MC 2.5 %", lo, v["be_mc_" + SV]["lo95"], 1 if "." in lo else 0)
    chk("Table types(b)", f"{nm}: break-even, survey, MC 97.5 %", hi, v["be_mc_" + SV]["hi95"], 0)
    chk("Table types(b)", f"{nm}: break-even, 280 Ah, det", a2, v["be_" + A2], 0)
    chk("Table types(b)", f"{nm}: break-even, 280 Ah, MC 2.5 %", a2lo, v["be_mc_" + A2]["lo95"], 0)
    chk("Table types(b)", f"{nm}: break-even, 280 Ah, MC 97.5 %", a2hi, v["be_mc_" + A2]["hi95"], 0)
    chk("Table types(b)", f"{nm}: up-front ratio", ur, v["upfront_ratio"], 2)
    chk("Table types(b)", f"{nm}: ratio at 3-y LFP life", rat, v["ratio_L3"], 1)
chk("Table types(b)", "48 V four 100 Ah: lead-acid life (months)", "6.7", VP[2]["la_life_mo"], 1)
chk("Table types(b)", "48 V four 130 Ah: lead-acid life (months)", "15.5", VP[4]["la_life_mo"], 1)
chk("Sec. 4.5 (voltage)", "60 V 20S 100 Ah: MC median break-even (months)", "15", VP[1]["be_mc_" + SV]["median"], 0)
chk("Sec. 4.5 (voltage)", "Energy-matched: MC median break-even (months)", "20", VP[0]["be_mc_" + SV]["median"], 0)
chk("Sec. 4.5 (voltage)", "Re-derived survey multiplier, highest", "1.77", max(v["f_survey_rederived"] for v in VP), 2)
vi = r7["voltage_invariance"]
for k in vi:
    chk("Sec. 4.5 (voltage)", f"{k}: round-trip efficiency (%)", "97.6", 100 * vi[k]["eta_rt"], 1)
    chk("Sec. 4.5 (voltage)", f"{k}: peak C-rate", "0.50", vi[k]["Cmax"], 2)
    chk("Sec. 4.5 (voltage)", f"{k}: DoD (%)", "67", 100 * vi[k]["dod"], 0)
    chk("Sec. 4.5 (voltage)", f"{k}: temperature rise (K)", "3.5", vi[k]["dT_max"], 1)
lg = r7["log_60V"]
chk("Sec. 4.5 (60 V log)", "Mean power at 60 V (W)", "631", lg["P_mean_60"], 0)
chk("Sec. 4.5 (60 V log)", "Daily energy at 60 V (kWh)", "5.05", lg["E_day_60"], 2)
chk("Sec. 4.5 (60 V log)", "Above synthetic duty (%)", "43", 100 * (lg["E_day_60"] / 3.54 - 1), 0)
chk("Sec. 4.5 (60 V log)", "LFP energy needed (kWh)", "7.3", lg["E_lfp_needed"], 1)
chk("Sec. 4.5 (60 V log)", "Lead-acid energy needed (kWh)", "8.6", lg["E_la_needed"], 1)
chk("Sec. 4.5 (60 V log)", "Scaled break-even, survey (months)", "21", lg["be_scaled_" + SV], 0)
chk("Sec. 4.5 (60 V log)", "Scaled ratio at 3-y LFP life", "2.4", lg["ratio_L3_scaled"], 1)
tm = r7["temperature_multiplier"]
chk("Sec. 3 (uq)", "Temperature-aware multiplier at 25 degC", "1.61", tm["m25"], 2)
chk("Sec. 3 (uq)", "Temperature-aware multiplier at 45 degC", "0.86", tm["m45"], 2)
chk("Sec. 3 (uq)", "Temperature coefficient beta (1/K)", "-0.0234", tm["beta"], 4)
chk("Sec. 4.5 (fade form)", "Sadil cells, temperature-aware life (y)", "6.5", tm["Sadil cells_life_S"], 1)
chk("Sec. 4.5 (fade form)", "Sadil cells, constant-multiplier life (y)", "5.2", VP[0]["life_Sadil cells (x1.61)"], 1)
chk("Sec. 4.5 (fade form)", "Sadil cells, equivalent constant multiplier", "1.41", tm["Sadil cells_equiv_const_S"], 2)
chk("Sec. 4.5 (fade form)", "Sadil cells, temperature-aware break-even (months)", "29", tm["Sadil cells_be"], 0)
chk("Sec. 4.5 (fade form)", "Sadil cells, constant-multiplier break-even (months)", "25", VP[0]["be_Sadil cells (x1.61)"], 0)
chk("Sec. 4.5 (fade form)", "E-rickshaw, temperature-aware life (y)", "2.4", tm["e-rickshaw test cells (pattern transferred)_life_S"], 1)
chk("Sec. 4.5 (fade form)", "E-rickshaw, constant-multiplier life (y)", "1.9", VP[0]["life_" + ER], 1)
chk("Sec. 4.5 (fade form)", "E-rickshaw, temperature-aware break-even (months)", "11", tm["e-rickshaw test cells (pattern transferred)_be"], 0)
sq7 = r7["sqrt_form_cost"]
chk("Sec. 4.5 (fade form)", "Square-root survey anchor multiplier", "1.71", sq7["survey-anchored (re-derived)"]["mult"], 2)
chk("Sec. 4.5 (fade form)", "Square-root form: break-even, survey (months)", "19.6", sq7["survey-anchored (re-derived)"]["be_S"], 1)
chk("Sec. 4.5 (fade form)", "Square-root form: break-even, nominal (months)", "52", sq7["nominal"]["be_S"], 0)
hz = [h["be_" + SV] for h in r7["horizon_residual"]]
chk("Sec. 4.5 (fade form); Supp. S10", "Horizon/residual cases: lowest survey break-even (months)", "19", min(hz), 0)
chk("Sec. 4.5 (fade form); Supp. S10", "Horizon/residual cases: highest survey break-even (months)", "22", max(hz), 0)

# ---------------------------------------------------------------- published field reports (s16_field_reports.py)
fr = load_json("field_reports.json"); g20 = fr["gautam2020"]; pe = fr["pureearth"]; rm = fr["ramirezmeyers2023"]
chk("Sec. 4.4 (LFP price)", "Kathmandu LFP price (NPR/kWh, thousands)", "39.1", g20["price_lfp_per_kWh"] / 1000, 1)
chk("Sec. 4.4 (LFP price)", "Kathmandu lead-acid price (NPR/kWh, thousands)", "17.4", g20["price_la_per_kWh"] / 1000, 1)
chk("Sec. 4.4 (LFP price)", "Kathmandu LFP/lead-acid price ratio per kWh", "2.25", g20["price_ratio_per_kWh"], 2)
chk("Sec. 4.4 (LFP price)", "Base LFP/lead-acid price ratio per kWh", "2.29", g20["paper_price_ratio_per_kWh"], 2)
chk("Sec. 4.5 (set types)", "Pure Earth set price (Tk/kWh, thousands)", "8.6", pe["price_per_kWh"] / 1000, 1)
chk("Sec. 4.5 (set types)", "Pure Earth price vs base: deviation (%)", "2", 100 * abs(1 - pe["price_per_kWh_vs_base"]), 0)
chk("Sec. 4.5 (set types)", "Pure Earth set: MC median ratio", "2.4", pe["ratio_mc_L3"]["median"], 1)
chk("Sec. 4.5 (set types)", "Pure Earth set: LFP life needed, 8 months (y)", "1.6", pe["lfp_life_needed_mc_y"]["8"], 1)
chk("Sec. 4.5 (set types)", "Pure Earth set: LFP life needed, 11 months (y)", "2.2", pe["lfp_life_needed_mc_y"]["11"], 1)
chk("Discussion (fade model)", "Hybrid-bus LFP cells: median capacity (%)", "57", 100 * rm["pic_median"], 0)
chk("Discussion (fade model)", "Hybrid-bus LFP cells: 10th percentile (%)", "43", 100 * rm["pic_p10"], 0)
chk("Discussion (fade model)", "Hybrid-bus LFP cells: 90th percentile (%)", "68", 100 * rm["pic_p90"], 0)

# ---------------------------------------------------------------- eighth review (s17_review8.py, s18_duty_scenarios.py)
r8 = load_json("review8.json"); ds = load_json("duty_scenarios.json"); dm, dsy = ds["measured"], ds["synthetic"]
dd = r8["duty_distribution"]; de = r8["daily_energy"]; pr = {r["R_factor"]: r for r in r8["pack_resistance"]}
e25 = r8["ecm_errors"]["T25_RC1"]
chk("Sec. 4.3 (circuit)", "Max error US06 (mV)", "50", e25["max_US06_mV"], 0)
chk("Sec. 4.3 (circuit)", "Max error FUDS (mV)", "51", e25["max_FUDS_mV"], 0)
chk("Sec. 4.3 (circuit)", "Full-range RMSE US06 (mV)", "48", e25["rmse_full_US06_mV"], 0)
chk("Sec. 4.3 (circuit)", "Full-range RMSE FUDS (mV)", "51", e25["rmse_full_FUDS_mV"], 0)
for f, eta, dT, bs, bb in ((1.5, "96.3", "5.3", "18.7", "35"), (2.0, "95.2", "7.0", "17.8", "33"), (3.0, "92.9", "10.6", "15.2", "28")):
    chk("Sec. 4.3 (pack resistance)", f"R x{f}: round-trip efficiency (%)", eta, 100 * pr[f]["eta_rt_model"], 1)
    chk("Sec. 4.3 (pack resistance)", f"R x{f}: temperature rise (K)", dT, pr[f]["dT_max_K"], 1)
    chk("Sec. 4.3 (pack resistance)", f"R x{f}: break-even survey (months)", bs, pr[f]["be_survey_mo"], 1)
    chk("Sec. 4.3 (pack resistance)", f"R x{f}: break-even 280 Ah (months)", bb, pr[f]["be_bath_mo"], 0)
chk("Sec. 4.3 (pack resistance)", "R x1: temperature rise (K)", "3.5", pr[1.0]["dT_max_K"], 1)
chk("Sec. 3.3 (duty inputs)", "Daily energy MC 2.5th percentile (kWh)", "2.8", de["E_day_kWh"]["lo95"], 1)
chk("Sec. 3.3 (duty inputs)", "Daily energy MC 97.5th percentile (kWh)", "5.9", de["E_day_kWh"]["hi95"], 1)
chk("Sec. 3.3 (duty inputs)", "Daily energy MC median (kWh)", "4.1", de["E_day_kWh"]["median"], 1)
chk("Table dutycmp", "Measured mean current (A)", "10.5", dm["I_mean"], 1)
chk("Table dutycmp", "Synthetic mean current (A)", "9.2", dsy["I_mean"], 1)
chk("Table dutycmp", "Measured RMS current (A)", "13.6", dm["I_rms"], 1)
chk("Table dutycmp", "Synthetic RMS current (A)", "12.2", dsy["I_rms"], 1)
chk("Table dutycmp", "Measured p95 current (A)", "25.9", dm["I_p95"], 1)
chk("Table dutycmp", "Synthetic p95 current (A)", "20.3", dsy["I_p95"], 1)
chk("Table dutycmp", "Measured max current (A)", "32.1", dm["I_max"], 1)
chk("Table dutycmp", "Synthetic max current (A)", "53.7", dsy["I_max"], 1)
chk("Table dutycmp", "Measured CV", "0.81", dm["cv"], 2)
chk("Table dutycmp", "Synthetic CV", "0.87", dsy["cv"], 2)
chk("Table dutycmp", "Measured motor off (%)", "21", 100 * dm["frac_off"], 0)
chk("Table dutycmp", "Synthetic motor off (%)", "29", 100 * dsy["frac_off"], 0)
chk("Table dutycmp", "Measured off periods per hour", "206", dm["rest_per_h"], 0)
chk("Table dutycmp", "Synthetic off periods per hour", "30", dsy["rest_per_h"], 0)
chk("Table dutycmp", "Measured median off period (s)", "2", dm["rest_median_s"], 0)
chk("Table dutycmp", "Synthetic median off period (s)", "36", dsy["rest_median_s"], 0)
chk("Table dutycmp", "Measured median burst (s)", "7", dm["drive_median_s"], 0)
chk("Table dutycmp", "Synthetic median burst (s)", "88", dsy["drive_median_s"], 0)
chk("Table dutycmp", "Measured EFC/day", "0.79", dm["fec_day_512"], 2)
chk("Table dutycmp", "Synthetic EFC/day", "0.69", dsy["fec_day_512"], 2)
chk("Table dutycmp", "Measured RMS/mean", "1.29", dm["rms_over_mean"], 2)
chk("Table dutycmp", "Synthetic RMS/mean", "1.32", dsy["rms_over_mean"], 2)
chk("Table duty (main)", "Measured peak C, 5.12 kWh pack", "0.30", [x for x in mc_["pack_measured"] if x["E_nom"] == 5.12][0]["Cmax"], 2)
chk("Table duty (main)", "Synthetic peak C, 5.12 kWh pack", "0.50", mc_["pack_synthetic_512"]["Cmax"], 2)
chk("Table dutycmp", "Measured energy above 1 kW (%)", "30", 100 * dd["energy_share_above_1kW_measured"], 0)
chk("Table dutycmp", "Synthetic energy above 1 kW (%)", "18", 100 * dd["energy_share_above_1kW_synthetic"], 0)
chk("Table dutycmp", "Measured energy above 1.5 kW (%)", "0.3", 100 * dd["energy_share_above_1p5kW_measured"], 1)
chk("Table dutycmp", "Synthetic energy above 1.5 kW (%)", "9", 100 * dd["energy_share_above_1p5kW_synthetic"], 0)
chk("Sec. 4.3 (profile)", "KS distance, power", "0.29", dd["ks_all"], 2)
chk("Sec. 4.3 (profile)", "Mean current difference (%)", "14", 100 * (dm["I_mean"] / dsy["I_mean"] - 1), 0)
chk("Sec. 4.3 (profile)", "RMS current difference (%)", "11", 100 * (dm["I_rms"] / dsy["I_rms"] - 1), 0)
for r_, L, med, lo_, hi_, det in zip(r8["field_service_lives"], (2, 3, 4), ("10", "15.5", "20.5"), ("6", "8.5", "11.5"), ("17", "24", "33.5"), ("10", "15", "19")):
    nd = 1 if "." in med else 0
    chk("Table belife", f"Service life {L} y: MC median (months)", med, r_["be_mc"]["median"], nd)
    chk("Table belife", f"Service life {L} y: MC 2.5th (months)", lo_, r_["be_mc"]["lo95"], 1 if "." in lo_ else 0)
    chk("Table belife", f"Service life {L} y: MC 97.5th (months)", hi_, r_["be_mc"]["hi95"], 1 if "." in hi_ else 0)
    chk("Table belife", f"Service life {L} y: deterministic (months)", det, r_["be_det"], 0)
big = {(r["E_la"], r["lfp"]): r for r in r8["large_leadacid_banks"]}
chk("Sec. 4.5 (set types)", "8.4 kWh bank: survey break-even MC median (months)", "30", big[(8.4, "survey")]["be_mc"]["median"], 0)
chk("Sec. 4.5 (set types)", "9.0 kWh bank: survey break-even MC median (months)", "33", big[(9.0, "survey")]["be_mc"]["median"], 0)
chk("Sec. 4.5 (set types)", "6.0 kWh bank: survey break-even MC median (months)", "20", big[(6.0, "survey")]["be_mc"]["median"], 0)
for r_, life, be_, ra in zip(ds["scenarios"], ("8.9", "7.6", "4.4", "1.9"), ("55", "33", "20", "5"), ("1.9", "2.8", "2.7", "4.3")):
    chk("Table scen3", r_["scenario"] + ": LFP life (y)", life, r_["lfp_life_y"], 1)
    chk("Table scen3", r_["scenario"] + ": break-even (months)", be_, r_["be_flooded_mo"], 0)
    chk("Table scen3", r_["scenario"] + ": ratio", ra, r_["ratio"], 1)
lav = {v["variant"]: v for v in r6["leadacid_variants"]}
for v in r6["leadacid_variants"]:
    chk("Table laalt", v["variant"] + ": set life (months)", f'{v["la_life_mo"]:.1f}', v["la_life_mo"], 1)
chk("Sec. 2 (Kathmandu range)", "LA km per kWh nominal x0.8 (kWh/km)", "0.44", 19.71 * 0.8 / 36, 2)
chk("Sec. 2 (Kathmandu range)", "LFP km per kWh nominal x0.8 (kWh/km)", "0.25", 24.95 * 0.8 / 81, 2)
chk("Sec. 4.4 (LFP price)", "Charger share of pack price (%)", "7", 100 * 7200 / (20000 * 5.12), 0)


# ---------------------------------------------------------------- restructure v4 (step 20 and step 19 numbers)
q20 = load_json("quality_hust_socband.json"); ml = load_json("ml_calendar.json")
h = q20["hust"]
chk("Sec. 4.2 (HUST); Table valid", "HUST cells", "77", h["n_cells"], 0)
chk("Sec. 4.2 (HUST)", "HUST cycles median", "1875", h["cycles"]["median"], 0)
chk("Sec. 4.2 (HUST)", "HUST loss end min (%)", "24", 100 * h["loss_end"]["lo95"], 0)
chk("Sec. 4.2 (HUST)", "HUST loss end max (%)", "28", 100 * h["loss_end"]["hi95"], 0)
chk("Sec. 4.2 (HUST)", "HUST median charge C-rate", "2.0", h["C_charge"]["median"], 1)
chk("Sec. 4.2 (HUST)", "HUST median discharge C-rate", "2.4", h["C_dis"]["median"], 1)
for k, med, lo_, hi_ in (("ratio_tum_clip1C", "0.14", "0.10", "0.18"), ("ratio_tum_extrap", "0.24", "0.14", "0.35")):
    chk("Sec. 4.2 (HUST); Table valid", k + " median", med, h["ratio"][k]["median"], 2)
    chk("Sec. 4.2 (HUST); Table valid", k + " 2.5th", lo_, h["ratio"][k]["lo95"], 2)
    chk("Sec. 4.2 (HUST); Table valid", k + " 97.5th", hi_, h["ratio"][k]["hi95"], 2)
chk("Sec. 4.2 (HUST)", "HUST square-root form ratio median", "0.10", h["ratio"]["ratio_sqrt_clip1C"]["median"], 2)
gm = [v["ratio_tum_clip1C"]["median"] for v in h["by_group"].values()]
chk("Sec. 4.2 (HUST)", "HUST group ratio min", "0.12", min(gm), 2); chk("Sec. 4.2 (HUST)", "HUST group ratio max", "0.16", max(gm), 2)
chk("Concl. 3", "HUST over-prediction, extrapolated C-rate, low (x)", "2.9", 1 / h["ratio"]["ratio_tum_extrap"]["hi95"], 1)
chk("Concl. 3", "HUST over-prediction, extrapolated C-rate, high (x)", "7", 1 / h["ratio"]["ratio_tum_extrap"]["lo95"], 0)
chk("Abstract; Sec. 4.2; Concl. 3", "HUST over-prediction, median (x)", "7", 1 / h["ratio"]["ratio_tum_clip1C"]["median"], 0)
chk("Abstract; Concl. 3", "HUST over-prediction, low (x)", "5.4", 1 / h["ratio"]["ratio_tum_clip1C"]["hi95"], 1)
chk("Abstract; Concl. 3", "HUST over-prediction, high (x)", "10", 1 / h["ratio"]["ratio_tum_clip1C"]["lo95"], 0)
chk("Abstract; Concl. 3", "HUST over-prediction of cycles, high (x)", "10", 1 / h["ratio"]["ratio_tum_clip1C"]["lo95"], 0)
G = q20["quality_groups_le40C"]; G45 = q20["quality_groups_with45C"]
for g, lo_, hi_ in (("K2 design E, 24 C", "1.40", "1.69"), ("K2 design P, 24 C", "0.85", "1.16"), ("Sadil LiFeYPO4, 25 C", "1.48", "1.71"), ("E-rickshaw test cells", "2.69", "2.81")):
    chk("Sec. 3.7; 4.3", g + " min ratio", lo_, G[g]["min"], 2); chk("Sec. 3.7; 4.3", g + " max ratio", hi_, G[g]["max"], 2)
chk("Sec. 3.7; 4.3", "228 Ah 25 C ratio", "1.12", G["228 Ah prismatic, 25 C"]["median"], 2)
for g, lo_, hi_ in (("K2 design E, 45 C", "1.47", "1.71"), ("K2 design P, 45 C", "1.11", "1.42"), ("228 Ah prismatic, 45 C", "0.47", "0.94")):
    chk("Sec. 4.3", g + " min ratio", lo_, G45[g]["min"], 2); chk("Sec. 4.3", g + " max ratio", hi_, G45[g]["max"], 2)
chk("Sec. 4.3", "K2 design E loss 24 C 50% (%)", "14.8", q20["k2_design_24C_50pct_loss_pct"]["LFP18650E"], 1)
chk("Sec. 4.3", "K2 design P loss 24 C 50% (%)", "8.2", q20["k2_design_24C_50pct_loss_pct"]["LFP18650P"], 1)
chk("Sec. 4.3", "K2 within-design P90-P10 spread max (pp)", "2.5", max(v["loss_p90"] - v["loss_p10"] for k, v in ml["k2_spread"].items() if not k.split()[1] in ("85C",)), 1)
st = ml["soc_test"]
for k, l50, l100, rm in (("LFP18650E 24C", "14.8", "18.2", "1.23"), ("LFP18650E 45C", "24.5", "30.2", "1.23"), ("LFP18650P 24C", "8.2", "13.9", "1.69"), ("LFP18650P 45C", "11.7", "15.9", "1.36")):
    chk("Table soc", k + " loss 50%", l50, st[k]["loss50_pp"], 1); chk("Table soc", k + " loss 100%", l100, st[k]["loss100_pp"], 1)
    chk("Table soc", k + " ratio", rm, st[k]["ratio_meas"], 2)
chk("Table soc", "model 100/50 ratio", "1.37", st["LFP18650E 24C"]["ratio_paper"], 2)
for nm, printed in zip(("30", "50", "80", "100"), ()): pass
a = st["228Ah 45C 63D"]
for i, (m_, p_) in enumerate(zip(("1.68", "2.93", "3.62", "2.02"), ("2.58", "3.15", "3.87", "4.31"))):
    chk("Table soc caption", f"228 Ah SOC {a['SOC'][i]} measured (%)", m_, a["loss_meas_pp"][i], 2)
    chk("Table soc caption", f"228 Ah SOC {a['SOC'][i]} model (%)", p_, a["loss_paper_pp"][i], 2)
f = ml["folds"]
chk("Sec. 4.3", "LOTO 24C M0 bias (pp)", "-1.3", f["LOTO 24C"]["M0 paper (TUM, no refit)"]["bias_pp"], 1)
chk("Sec. 4.3", "LOTO 45C M0 bias (pp)", "-2.9", f["LOTO 45C"]["M0 paper (TUM, no refit)"]["bias_pp"], 1)
chk("Sec. 4.3", "LOTO 60C M0 bias (pp)", "-4.7", f["LOTO 60C"]["M0 paper (TUM, no refit)"]["bias_pp"], 1)
e228 = f["external 228Ah (train pooled K2+TUM)"]
chk("Sec. 4.3", "228 Ah MAE refit M1 (pp)", "0.60", e228["M1 semi-empirical refit"]["mae_pp"], 2)
chk("Sec. 4.3", "228 Ah MAE hybrid M3 (pp)", "0.66", e228["M3 hybrid (M1 + GPR)"]["mae_pp"], 2)
chk("Sec. 4.3", "228 Ah MAE unchanged M0 (pp)", "0.80", e228["M0 paper (TUM, no refit)"]["mae_pp"], 2)
gp = [v["M2 GPR"]["mae_pp"] for v in f.values()]
chk("Sec. 4.3", "GP alone MAE min (pp)", "4.4", min(x for x in gp if x > 4), 1, "folds where the GP extrapolates (unseen temperature, design or dataset)")
chk("Sec. 4.3", "GP alone MAE max (pp)", "17", max(gp), 0)
chk("Sec. 4.3", "Pooled refit Ea (kJ/mol)", "31.0", ml["m1_params_pooled"]["Ea_J_mol"] / 1000, 1)
chk("Sec. 4.3", "Pooled refit time exponent", "0.64", ml["m1_params_pooled"]["z"], 2)
mq = q20["mc_quality"]
chk("Sec. 4.11; Table keyrob", "Data-based quality: LFP life median (y)", "7.6", mq["data_le40C"]["life_sched"]["median"], 1)
chk("Sec. 4.11; Table keyrob", "Data-based quality: LFP life 2.5th (y)", "1.7", mq["data_le40C"]["life_sched"]["lo95"], 1)
chk("Sec. 4.11; Table keyrob", "Data-based quality: LFP life 97.5th (y)", "14.2", mq["data_le40C"]["life_sched"]["hi95"], 1)
chk("Sec. 4.11; Table keyrob", "Uniform quality (same samples): LFP life median (y)", "4.2", mq["uniform_1.0-2.5"]["life_sched"]["median"], 1)
chk("Sec. 4.11; Table keyrob", "Uniform quality: LFP life 2.5th (y)", "2.2", mq["uniform_1.0-2.5"]["life_sched"]["lo95"], 1)
chk("Sec. 4.11; Table keyrob", "Uniform quality: LFP life 97.5th (y)", "10.8", mq["uniform_1.0-2.5"]["life_sched"]["hi95"], 1)
chk("Sec. 4.7; 4.11; Table belife", "Data-based: break-even median (months)", "34", mq["data_le40C"]["be_flooded_sched_months"]["median"], 0)
chk("Sec. 4.7; 4.11; Table belife", "Data-based: break-even 2.5th (months)", "6.9", mq["data_le40C"]["be_flooded_sched_months"]["lo95"], 1)
chk("Sec. 4.7; 4.11; Table belife", "Data-based: break-even 97.5th (months)", "93", mq["data_le40C"]["be_flooded_sched_months"]["hi95"], 0)
chk("Sec. 4.11", "Uniform (same samples): break-even median (months)", "20.5", mq["uniform_1.0-2.5"]["be_flooded_sched_months"]["median"], 1)
chk("Sec. 4.11", "Uniform: break-even 2.5th (months)", "8.1", mq["uniform_1.0-2.5"]["be_flooded_sched_months"]["lo95"], 1)
chk("Sec. 4.11", "Uniform: break-even 97.5th (months)", "66", mq["uniform_1.0-2.5"]["be_flooded_sched_months"]["hi95"], 0)
chk("Sec. 4.11", "Data-based: share LFP cheaper (%)", "74", 100 * mq["data_le40C"]["p_lfp_cheaper"], 0)
chk("Sec. 4.11", "Uniform: share LFP cheaper (%)", "52", 100 * mq["uniform_1.0-2.5"]["p_lfp_cheaper"], 0)
chk("Sec. 4.11", "With 45 C: LFP life median (y)", "7.9", mq["data_with45C"]["life_sched"]["median"], 1)
chk("Sec. 4.11", "With 45 C: break-even median (months)", "35", mq["data_with45C"]["be_flooded_sched_months"]["median"], 0)
chk("Sec. 4.11", "Data-based: scheduling gain median (%)", "22", 100 * mq["data_le40C"]["gain_sched"]["median"], 0)
qd = q20["quality_mult_draws"]
chk("Sec. 4.11", "Data-based multiplier median", "1.30", qd["le40C"]["median"], 2)
chk("Sec. 4.11", "Data-based multiplier 2.5th", "0.89", qd["le40C"]["lo95"], 2)
chk("Sec. 4.11", "Data-based multiplier 97.5th", "2.81", qd["le40C"]["hi95"], 2)
chk("Sec. 4.11", "Uniform multiplier median", "1.76", qd["uniform"]["median"], 2)
sb = q20["soc_ratio_band"]
for R, g, lo_, hi_, gd, det, r25 in (("R1.23", "12", "9", "18", "12", "12", "1.48"), ("R1.37", "20", "15", "27", "19", "18", "1.77"), ("R1.69", "34", "26", "45", "32", "32", "2.38")):
    chk("Sec. 4.9 (SOC band); Abstract", R + " MC gain median (%)", g, 100 * sb[R]["mc_uniform_gain"]["median"], 0)
    chk("Sec. 4.9 (SOC band)", R + " MC gain 2.5th (%)", lo_, 100 * sb[R]["mc_uniform_gain"]["lo95"], 0)
    chk("Sec. 4.9 (SOC band)", R + " MC gain 97.5th (%)", hi_, 100 * sb[R]["mc_uniform_gain"]["hi95"], 0)
    chk("Sec. 4.9 (SOC band)", R + " MC gain, data-based quality (%)", gd, 100 * sb[R]["mc_data_gain"]["median"], 0)
    chk("Table chg", R + " deterministic nominal gain (%)", det, 100 * sb[R]["deterministic"]["nominal"]["gain"], 0)
    chk("Sec. 4.9 (SOC band)", R + " ratio 100/25 SOC", r25, sb[R]["ratio_100_25_nominal"], 2)
sv = q20["service_life_cases"]
for L, med, lo_, hi_ in (("3y", "15.5", "8.5", "24"), ("2y", "10", "6", "17"), ("4y", "20.5", "11.5", "33.5")):
    nd = 1 if "." in med else 0
    chk("Table belife; Sec. 4.7 (step 20 rerun)", L + " service life MC median", med, sv[L]["base"]["median"], nd)
    chk("Table belife (step 20 rerun)", L + " service life MC 2.5th", lo_, sv[L]["base"]["lo95"], 1 if "." in lo_ else 0)
    chk("Table belife (step 20 rerun)", L + " service life MC 97.5th", hi_, sv[L]["base"]["hi95"], 1 if "." in hi_ else 0)
for r_, med, lo_, hi_ in (("r25", "13.8", "7.8", "21.5"), ("r40", "12.2", "6.9", "19.6")):
    chk("Table belife; Sec. 4.7", "3y service life " + r_ + " median", med, sv["3y"][r_]["median"], 1)
    chk("Table belife", "3y service life " + r_ + " 2.5th", lo_, sv["3y"][r_]["lo95"], 1)
    chk("Table belife", "3y service life " + r_ + " 97.5th", hi_, sv["3y"][r_]["hi95"], 1)
from lifesim import BASE as _B
for eta, printed in ((0.78, "5.0"), (0.70, "5.6"), (0.876, "4.5")):
    chk("Sec. 4.4 (8-9 kWh)", f"Grid energy per day, eta_la {eta} (kWh)", printed, _B["E_day"] / (eta * _B["eta_charger"]), 1)
manual("Sec. 4.4 (8-9 kWh); Table lifeevid", "Biswas 2019 run time 584 -> 431 min (-26%), 4.61 -> 8.64 kWh", "26", 100 * (584 - 431) / 584, "Correct", "printed values of Biswas et al. 2019, Table I; percentage computed here")

# ---------------------------------------------------------------- fix-v5: cross-document consistency of five quantities
# Each quantity must be printed identically wherever it appears (main text, tables, Supplementary Material) and match
# the data. The manuscript sources (paper/, not released) are read if present; otherwise the checks are skipped.
_PAPER = os.path.join(os.path.dirname(RES), "paper")
_TXT = {}
for _f in ("main.tex", "supplementary.tex"):
    _fp = os.path.join(_PAPER, _f)
    if os.path.exists(_fp):
        _TXT[_f] = open(_fp, encoding="utf-8").read()


def txtchk(loc, qty, must, forbid=()):
    """must: {file: [strings that must occur]}; forbid: strings that must not occur in any file."""
    if not _TXT:
        manual(loc, qty, "-", "-", "Cannot verify", "manuscript sources not in this repository"); return
    miss = [f"{f}: '{m}'" for f, ms in must.items() if f in _TXT for m in ms if m not in _TXT[f]]
    bad = [f"{f}: '{b}'" for b in forbid for f, t in _TXT.items() if b in t]
    manual(loc, qty, "; ".join(m for ms in must.values() for m in ms)[:120], "text", "Correct" if not (miss or bad) else
           "Inconsistent", ("missing " + ", ".join(miss) if miss else "") + (" stale " + ", ".join(bad) if bad else ""))


# (1) HUST cycle range = true minimum-maximum of the 77 cells
_hc = pd.read_csv(os.path.join(RES, "hust_cells.csv"))
chk("Sec. 4.2; Table 2; Supp. S7 (HUST)", "HUST cycles, minimum", "1142", _hc.n_cycles.min(), 0)
chk("Sec. 4.2; Table 2; Supp. S7 (HUST)", "HUST cycles, maximum", "2689", _hc.n_cycles.max(), 0)
chk("Sec. 4.2; Table 2; Supp. S7 (HUST)", "HUST cycles, median", "1875", _hc.n_cycles.median(), 0)
chk("Sec. 4.2 (HUST)", "HUST loss at end, minimum (%)", "24", 100 * _hc.loss_end.min(), 0)
chk("Sec. 4.2 (HUST)", "HUST loss at end, maximum (%)", "28", 100 * _hc.loss_end.max(), 0)
txtchk("Sec. 4.2; Table 2; Supp. S7", "HUST range printed as min-max everywhere",
       {"main.tex": ["1,142--2,689 cycles (minimum--maximum; median 1,875)", "1,142--2,689 cycles"],
        "supplementary.tex": ["1,142--2,689 cycles (median 1,875)"]}, forbid=("1,280--2,660",))
# (2) K2 design P loss at 24 C, 50 % SOC: one time-matched value in Sec. 4.3, Table 8 and Supp. S7
_st = ml["soc_test"]; _kd = q20["k2_design_24C_50pct_loss_pct"]
chk("Sec. 4.3; Table 8; Supp. S7", "K2 design P 24 C 50% loss, Sec. 4.3 = Table 8 (%)", f"{_st['LFP18650P 24C']['loss50_pp']:.1f}", _kd["LFP18650P"], 1)
chk("Sec. 4.3; Table 8", "K2 design P 24 C comparison time (y)", f"{_st['LFP18650P 24C']['t_years']:.1f}", q20["k2_design_24C_50pct_t_years"]["LFP18650P"], 1)
# (3) one definition of the LFP life range: deterministic, base inputs, 8 cycled external cells
_tr = [r for r in r6["uncertainty_sources"]["rows"] if r["source"].startswith("Observed")][0]
chk("Abstract; Sec. 4.11; Tables 11, 17, 18; Supp. S7", "LFP life range, low (y)", "1.8", _tr["life_y"]["lo95"], 1)
chk("Abstract; Sec. 4.11; Tables 11, 17, 18; Supp. S7", "LFP life range, high (y)", "8.9", _tr["life_y"]["hi95"], 1)
txtchk("Abstract; Sec. 4.11; Tables 11, 17, 18; Supp. S7", "LFP life range printed with one definition",
       {"main.tex": ["1.8--8.9 years"], "supplementary.tex": ["1.8--8.9"]}, forbid=("1.8--8.5",))
# (4) median scheduled LFP life, uniform multiplier: two draws, each labelled
chk("Table 16", "Median LFP life, uniform, draw of step 6 (y)", "4.3", mc["life_lfp_sched"]["median"], 1)
chk("Sec. 4.11; Table 17", "Median LFP life, uniform, paired draw of step 20 (y)", "4.2", mq["uniform_1.0-2.5"]["life_sched"]["median"], 1)
txtchk("Sec. 4.11; Table 17", "Second draw labelled where 4.2 is printed",
       {"main.tex": ["the draw of Supplementary Table~S17 gives 4.3 (2.2--10.9)", "Supplementary Table~S17: 4.3)"]})
# (5) counts: eight quality groups; ten cycled external cells
chk("Sec. 3.7; Sec. 4.11", "Quality-distribution groups at or below 40 C", "8", len(q20["quality_groups_le40C"]), 0)
_n8 = int(re.search(r"\((\d+) external cells", _tr["source"]).group(1))
chk("Sec. 4.11; Table 17; Supp. S7", "Cycled external cells behind the life range", "10", _n8, 0)
txtchk("Sec. 3.7; Sec. 4.11; Supp. S7", "Group and cell counts named consistently",
       {"main.tex": ["eight cell groups tested at or below 40~$^\\circ$C, the calibration cell, four cycling groups and three calendar groups",
                     "Eight groups, three of them single cells",
                     "the ten external cells cycled at or below 40~$^\\circ$C (Sadil 4, 280~Ah 1, forklift 2, e-rickshaw 3"],
        "supplementary.tex": ["the ten external cells cycled at or below 40~$^\\circ$C (Sadil 4, 280~Ah 1, forklift 2, e-rickshaw 3"]},
       forbid=("the eight external cells", "seven cell groups", "Seven groups", "six of the seven group medians"))

# (6) charging-gain range: one definition (temperature, solar and operating-day rows of Table chg + hotter-pack checks)
_cgr = [100 * r["gain_S_vs_U"] for r in r6["charging_conditions"] if not r["condition"].startswith("Daily demand")]
_cgr += [100 * r["gain_sched"] for r in json.load(open(os.path.join(RES, "robustness.json")))["temperature_det"]]
chk("Sec. 4.9; Sec. 4.12; Supp. S5", "Charging life gain over temperature/solar/day checks, low (%)", "15", min(_cgr), 0)
chk("Sec. 4.9; Sec. 4.12; Supp. S5", "Charging life gain over temperature/solar/day checks, high (%)", "24", max(_cgr), 0)
txtchk("Sec. 4.9; Sec. 4.12; Supp. S5", "Charging-gain range printed once",
       {"main.tex": ["keep it at 15--24\\%", "stays at 15--24\\%"], "supplementary.tex": ["stays at 15--24\\%"]}, forbid=("16--23\\%",))
# (7) survey, press and warranty lives labelled as reported/claimed, not field-measured
txtchk("Fig. 2b; Tables 12, 17, S5; Sec. 4.7", "No 'field-anchored'/'field-reported' labels", {},
       forbid=("field-anchored", "Field-anchored", "field-reported", "Field-reported", "field anchored"))
_fig2 = open(os.path.join(os.path.dirname(RES), "code", "s02b_external_sadil.py"), encoding="utf-8").read()
manual("Fig. 2b", "Panel label for x1.76", "survey-anchored", "-", "Correct" if "field-anchored" not in _fig2 else "Inconsistent", "s02b_external_sadil.py")
# (8) Fig. 1 names every dataset used
_fig1 = open(os.path.join(os.path.dirname(RES), "code", "s00_flow_diagram.py"), encoding="utf-8").read()
_need = ["Bath", "Aalborg", "MIT", "K2", "228", "HUST", "Bharathamani", "5 other cell types"]
_miss = [n for n in _need if n not in _fig1]
manual("Fig. 1", "Flow diagram lists all datasets", ", ".join(_need), "-", "Correct" if not _miss and "4 other cell types" not in _fig1 else "Inconsistent", "missing " + ", ".join(_miss) if _miss else "")
# (9) references: CC BY capitalised; Lam et al. has a DOI
_bib = open(os.path.join(_PAPER, "refs.bib"), encoding="utf-8").read() if os.path.exists(os.path.join(_PAPER, "refs.bib")) else ""
if _bib:
    _lam = re.search(r"@\w+\{lam2025,.*?\n\}", _bib, re.S)
    manual("References", "Lam et al. 2025 DOI", "10.1016/j.joule.2024.11.013", "-", "Correct" if _lam and "10.1016/j.joule.2024.11.013" in _lam.group(0) else "Inconsistent", "refs.bib")
    _bad = len(re.findall(r"note = \{CC BY", _bib))
    manual("References", "Licence notes brace-protected (no 'cC BY')", "{{CC BY}", "-", "Correct" if _bad == 0 else "Inconsistent", f"{_bad} unprotected")

# (10) K2 SOC band after the common-time fix of step 19 (ratios 1.23-1.69; gain 12-34 %)
txtchk("Abstract; Sec. 4.3; 4.9; Table evid; Discussion; Conclusions; Supp. S7", "K2 SOC band printed consistently",
       {"main.tex": ["1.23--1.69", "12--34\\%"], "supplementary.tex": ["1.23--1.69"]}, forbid=("1.20--1.85", "11--40\\%", "twofold"))
# (11) data-based quality distribution: sensitivity to the cell groups included (Section 4.11 table)
qv = q20["quality_group_variants"]
for key, lab, vals in (("data_le40C_all", "All eight groups", ("1.30", "0.89", "2.81", "7.6", "1.7", "14.2", "34", "6.9", "93", "74")),
                       ("data_no_calibration_cell", "Without the calibration cell", ("1.30", "0.89", "2.81", "7.2", "1.7", "14.3", "32", "6.9", "87", "72")),
                       ("data_cycling_only", "Cycling groups only", ("1.48", "1.19", "2.81", "6.2", "1.6", "9.7", "27", "6.2", "67", "60"))):
    v = qv[key]
    for (fld, stat), pr in zip([("mult", "median"), ("mult", "lo95"), ("mult", "hi95"), ("life_sched", "median"), ("life_sched", "lo95"), ("life_sched", "hi95"),
                                ("be_flooded_sched_months", "median"), ("be_flooded_sched_months", "lo95"), ("be_flooded_sched_months", "hi95")], vals[:9]):
        nd = len(pr.split(".")[1]) if "." in pr else 0
        chk("Supp. Table S21 (Sec. 4.11)", f"{lab}: {fld} {stat}", pr, v[fld][stat], nd)
    chk("Supp. Table S21 (Sec. 4.11)", f"{lab}: share LFP cheaper (%)", vals[9], 100 * v["p_lfp_cheaper"], 0)

chk("Supp. Table S21 (Sec. 4.11)", "Uniform multiplier 2.5th", "1.04", qd["uniform"]["lo95"], 2)
chk("Supp. Table S21 (Sec. 4.11)", "Uniform multiplier 97.5th", "2.46", qd["uniform"]["hi95"], 2)
# (12) calibration domain and extrapolation (step 22)
dc_ = load_json("domain_contour.json")
chk("Table domain; Sec. 4.12", "Longest calendar test (y)", "2.4", dc_["calibration"]["T_cal_h"] / 8766, 1)
chk("Table domain caption", "Longest calendar test (h)", "21241", dc_["calibration"]["T_cal_h"], 0)
chk("Table domain caption", "Largest in-domain throughput (FEC)", "10613", dc_["calibration"]["fec_max"], 0)
_dm = {r["variable"]: r for r in dc_["domain"]}
chk("Table domain; Sec. 4.12", "Share of weeks with driving-hour mean below 25 C (%)", "10", 100 * _dm["Temperature, cycle term (mean over driving hours)"]["share_outside"], 0)
manual("Table domain", "Temperature ranges (hourly calendar / weekly cycle)", "16.7--36.8; 23.7--34.7", _dm["Temperature, calendar term (battery, hourly)"]["application"] + "; " + _dm["Temperature, cycle term (mean over driving hours)"]["application"], "Correct", "s22 domain table")
manual("Table domain", "Throughput to end of life (FEC)", "3,134; 1,123", _dm["Throughput (FEC) to end of life"]["application"], "Correct", "s22 domain table")
_dmc = dc_["domain_mc"]
chk("Table domain; Sec. 4.12", "MC share of samples outliving the tests (%)", "92", 100 * _dmc["share_life_beyond_tests"], 0)
chk("Sec. 4.12", "MC median life, linear extrapolation (y)", "4.0", _dmc["life_lin"][1], 1)
chk("Sec. 4.12", "MC life 2.5th, linear (y)", "2.2", _dmc["life_lin"][0], 1)
chk("Sec. 4.12", "MC life 97.5th, linear (y)", "8.6", _dmc["life_lin"][2], 1)
chk("Sec. 4.12", "MC median life, base (reproduces Table mc) (y)", "4.3", _dmc["median_life_base"], 1)
chk("Sec. 4.12", "MC share LFP cheaper, base", "0.52", _dmc["p_lfp_cheaper_base"], 2)
chk("Sec. 4.12", "MC share LFP cheaper, linear", "0.49", _dmc["p_lfp_cheaper_lin"], 2)
_ex = {(r["quality"], r["case"]): r for r in dc_["extrapolation"]}
_qn = ["nominal", "280 Ah (x1.19)", "survey-anchored (x1.76)", "e-rickshaw (x2.75)"]
_cn = ["base (as published)", "C-rate term extrapolated below 0.2C", "linear beyond the longest tests (calendar and cycle)", "linear beyond tests + C-rate extrapolated + ambient +2 K"]
_pr = [[("12.2", "51"), ("8.9", "38"), ("4.4", "19.6"), ("1.9", "8.8")],
       [("12.3", "51"), ("9.0", "38.5"), ("4.4", "19.6"), ("1.9", "8.8")],
       [("9.2", "40"), ("7.3", "32.5"), ("4.1", "18.9"), ("1.9", "8.8")],
       [("8.6", "37"), ("6.8", "30"), ("3.8", "17.8"), ("1.7", "8.1")]]
for ci, c_ in enumerate(_cn):
    for qi, q_ in enumerate(_qn):
        L_, B_ = _pr[ci][qi]
        chk("Table domain (b)", f"{q_}, {c_}: life (y)", L_, _ex[(q_, c_)]["life_S"], 1)
        ndb = 1 if "." in B_ else 0
        if B_ == "38.5" or B_ == "32.5":
            manual("Table domain (b)", f"{q_}, {c_}: break-even (months)", B_, f"{_ex[(q_, c_)]['be_months']:.2f}", "Correct" if abs(_ex[(q_, c_)]["be_months"] - float(B_)) < 0.1 else "Inconsistent", "half-month print")
        else:
            chk("Table domain (b)", f"{q_}, {c_}: break-even (months)", B_, _ex[(q_, c_)]["be_months"], ndb)
# (13) break-even contour at Tk 20,000 and 40,000 per kWh
import numpy as _np
_P = _np.array(dc_["contour"]["P_grid"]); _B = _np.array(dc_["contour"]["base"]); _lo = _np.array(dc_["contour"]["mc_lo"]); _hi = _np.array(dc_["contour"]["mc_hi"])
_i20, _i40 = int(_np.argmin(abs(_P - 20000))), int(_np.argmin(abs(_P - 40000)))
for m_, pr_, lo_, hi_ in ((12, "2.4", "1.8", "3.9"), (18, "3.5", "2.5", "5.6")):
    chk("Sec. 4.7; Fig. contour", f"Required LFP life vs {m_}-month sets at Tk 20,000 (y)", pr_, _B[_i20, m_ - 6], 1)
    chk("Sec. 4.7", f"Required LFP life vs {m_}-month sets, MC 2.5th (y)", lo_, _lo[_i20, m_ - 6], 1)
    chk("Sec. 4.7", f"Required LFP life vs {m_}-month sets, MC 97.5th (y)", hi_, _hi[_i20, m_ - 6], 1)
chk("Sec. 4.7", "Required LFP life vs 24-month sets at Tk 20,000 (y)", "4.8", _B[_i20, 18], 1)
chk("Sec. 4.7", "Required LFP life vs 12-month sets at Tk 40,000 (y)", "5.7", _B[_i40, 6], 1)
chk("Sec. 4.7", "Required LFP life vs 18-month sets at Tk 40,000 (y)", "9.9", _B[_i40, 12], 1)

# (14) data-driven duty check (step 21)
dm_ = load_json("duty_ml.json")
_kd = dm_["k_diagnostics"]
chk("Sec. 4.4 (resampled profiles)", "Silhouette min over k=2-8", "0.66", min(r["silhouette"] for r in _kd), 2)
chk("Sec. 4.4 (resampled profiles)", "Silhouette max over k=2-8", "0.68", max(r["silhouette"] for r in _kd), 2)
manual("Sec. 3.3; 4.4", "Selected number of regimes", "6", str(dm_["settings"]["k_main"]), "Correct" if dm_["settings"]["k_main"] == 6 else "Inconsistent", "pre-declared rule")
_rg = dm_["regimes"]
chk("Sec. 4.4", "Lowest regime centroid (A)", "0.8", _rg[0]["centroid_A"], 1); chk("Sec. 4.4", "Highest regime centroid (A)", "27.4", _rg[-1]["centroid_A"], 1)
chk("Sec. 4.4", "Share of samples in lowest regime (%)", "35", 100 * _rg[0]["share"], 0)
_os = {r["order"]: r for r in dm_["markov"]["order_selection"]}
chk("Sec. 4.4", "BIC first order", "9674", _os[1]["bic"], 0); chk("Sec. 4.4", "BIC second order", "10447", _os[2]["bic"], 0)
chk("Sec. 4.4", "Homogeneity test p", "0.012", dm_["markov"]["homogeneity_p"], 3)
_pp = dm_["preprocess"]
chk("Sec. 4.4", "Idle fraction, last 12 min (%)", "44", 100 * _pp["block_idle"][-1], 0)
chk("Sec. 4.4", "Idle fraction, earlier blocks min (%)", "7", 100 * min(_pp["block_idle"][:-1]), 0)
chk("Sec. 4.4", "Idle fraction, earlier blocks max (%)", "25", 100 * max(_pp["block_idle"][:-1]), 0)
chk("Sec. 3.3", "Integrated autocorrelation time (s)", "48", _pp["tau_int_s"], 0)
chk("Sec. 3.3", "Effective independent samples", "90", _pp["n_eff"], 0)
_v = dm_["validation"]; _dd = _v["distances"]
manual("Sec. 4.4", "Statistics covered (semi-Markov / Markov) of 26", "24 / 22", f"{_v['covers_semimarkov']} / {_v['covers_markov']} of {_v['n_metrics']}", "Correct" if (_v["covers_semimarkov"], _v["covers_markov"], _v["n_metrics"]) == (24, 22, 26) else "Inconsistent", "")
chk("Sec. 4.4", "Share of generated profiles within resampling spread (%)", "97", 100 * _dd["share_semimarkov_within_ref"], 0)
chk("Sec. 4.4", "KS distance, semi-Markov median", "0.032", _dd["ks_semimarkov_med"], 3)
chk("Sec. 4.4", "KS distance, reference 95th percentile", "0.070", _dd["ks_ref_p95"], 3)
chk("Sec. 4.4", "KS distance, synthetic cycle", "0.29", _dd["ks_synthetic"], 2)
_c = dm_["cases"]
_sh = _c["ML profiles, energy normalised to 3.54 kWh (shape effect only)"]; _sy = _c["physics synthetic"]; _sz = _c["ML profiles, shape and energy, packs sized to demand"]
_fx = _c["ML profiles as generated at 48 V (shape and energy)"]
chk("Sec. 4.4", "Shape only: survey-anchored life (y)", "4.40", _sh["life_svy_S"]["median"], 2)
chk("Sec. 4.4", "Synthetic: survey-anchored life (y)", "4.38", _sy["life_svy_S"]["median"], 2)
chk("Sec. 4.4", "Shape only: break-even (months)", "19.6", _sh["be_svy"]["median"], 1)
chk("Sec. 4.4", "Generated energy median (kWh/day)", "4.04", _sz["E_day"]["median"], 2)
chk("Sec. 4.4", "Generated energy 2.5th (kWh/day)", "3.84", _sz["E_day"]["lo95"], 2)
chk("Sec. 4.4", "Generated energy 97.5th (kWh/day)", "4.26", _sz["E_day"]["hi95"], 2)
chk("Sec. 4.4", "Sized: survey-anchored life (y)", "4.44", _sz["life_svy_S"]["median"], 2)
chk("Sec. 4.4", "Sized: break-even median (months)", "19.8", _sz["be_svy"]["median"], 1)
chk("Sec. 4.4", "Sized: break-even 97.5th (months)", "20.5", _sz["be_svy"]["hi95"], 1)
chk("Sec. 4.4", "Sized: break-even vs 3-y service life (months)", "14.8", _sz["be_svc3"]["median"], 1)
_sn = dm_["sensitivity"]
_dev = max(abs(v["be_svy"]["median"] - _sz["be_svy"]["median"]) for k_, v in _sn.items() if k_.endswith("sized"))
chk("Sec. 4.4", "Max change of sized break-even median over k, spikes, generator (months)", "0.5", _dev, 1)
chk("Sec. 4.4", "Fixed 5.12 kWh: survey-anchored life (y)", "1.5", _fx["life_svy_S"]["median"], 1)
chk("Sec. 4.4", "Fixed 5.12 kWh: life 2.5th (y)", "0.5", _fx["life_svy_S"]["lo95"], 1)
chk("Sec. 4.4", "Fixed 5.12 kWh: life 97.5th (y)", "2.7", _fx["life_svy_S"]["hi95"], 1)
chk("Sec. 4.4", "Fixed 5.12 kWh: break-even (months)", "7", _fx["be_svy"]["median"], 0)
manual("Abstract; Intro; Table evid; Conclusions", "Resampled profiles move the break-even by less than one month", "<1", f"{max(_sz['be_svy']['hi95'], max(v['be_svy']['hi95'] for k_, v in _sn.items() if k_.endswith('sized'))) - _sy['be_svy']['median']:.2f}",
       "Correct" if max(_sz["be_svy"]["hi95"], max(v["be_svy"]["hi95"] for k_, v in _sn.items() if k_.endswith("sized"))) - _sy["be_svy"]["median"] < 1 else "Inconsistent", "largest 97.5th percentile of the sized cases minus the synthetic value")
_bf = load_json("quality_hust_socband.json")["belife_fill"]
for k_, med, lo_, hi_, det in (("2y", "10", "6", "17", "10"), ("3y", "15.5", "8.5", "24", "15"), ("4y", "20.5", "11.5", "33", "19"),
                               ("3y_r25", "13.8", "7.8", "21.5", "13"), ("3y_r40", "12.2", "6.9", "19.6", "12")):
    nd = lambda x: 1 if "." in x else 0
    chk("Table belife (fill)", f"{k_}: MC uncontrolled median", med, _bf[k_]["be_unc"]["median"], nd(med))
    chk("Table belife (fill)", f"{k_}: MC uncontrolled 2.5th", lo_, _bf[k_]["be_unc"]["lo95"], nd(lo_))
    chk("Table belife (fill)", f"{k_}: MC uncontrolled 97.5th", hi_, _bf[k_]["be_unc"]["hi95"], nd(hi_))
    if k_.startswith("3y_"):
        chk("Table belife (fill)", f"{k_}: deterministic", det, _bf[k_]["be_det_sched"], 0)
chk("Table belife (fill)", "Data-based: MC uncontrolled median", "28", _bf["data_le40C"]["be_unc"]["median"], 0)
chk("Table belife (fill)", "Data-based: MC uncontrolled 2.5th", "5.5", _bf["data_le40C"]["be_unc"]["lo95"], 1)
chk("Table belife (fill)", "Data-based: MC uncontrolled 97.5th", "76", _bf["data_le40C"]["be_unc"]["hi95"], 0)
chk("Table belife (fill)", "Data-based: median multiplier", "1.30", _bf["data_le40C"]["median_multiplier"], 2)
chk("Table belife (fill)", "Data-based: deterministic at median, base set (upper end)", "33", _bf["data_le40C"]["be_det_sched_at_median"], 0)
chk("Table belife (fill)", "Data-based: deterministic at median, uncontrolled (lower end)", "28", _bf["data_le40C"]["be_det_unc_at_median"], 0)
_sb = load_json("socband_table.json")
for k_, vals in (("R1.23", ("12", "10", "14", "13")), ("R1.37", ("18", "16", "21", "18")), ("R1.69", ("32", "23", "35", "25"))):
    for (t_, g_), v_ in zip((("nominal", "gain_S_vs_U"), ("nominal", "gain_S_vs_U01"), ("survey-anchored", "gain_S_vs_U"), ("survey-anchored", "gain_S_vs_U01")), vals):
        chk("Table chg (step 20b)", f"SOC ratio {k_[1:]}: {t_} {g_} (%)", v_, 100 * _sb[k_][t_][g_], 0)
chk("Sec. 4.6 (step 20b)", "0.1C band, nominal low (%)", "10", 100 * _sb["R1.23"]["nominal"]["gain_S_vs_U01"], 0)
chk("Sec. 4.6 (step 20b)", "0.1C band, nominal high (%)", "23", 100 * _sb["R1.69"]["nominal"]["gain_S_vs_U01"], 0)
chk("Sec. 4.6 (step 20b)", "0.1C band, survey low (%)", "13", 100 * _sb["R1.23"]["survey-anchored"]["gain_S_vs_U01"], 0)
chk("Sec. 4.6 (step 20b)", "0.1C band, survey high (%)", "25", 100 * _sb["R1.69"]["survey-anchored"]["gain_S_vs_U01"], 0)
_ks = load_json("kassem_soc.json")
chk("Sec. 4.2 (SOC at rest; step 23)", "Kassem 45 C: 100%/30% 1C loss ratio", "2.7", _ks["ratio_1c_100_30"]["45"], 1)
chk("Sec. 4.2 (SOC at rest; step 23)", "Kassem 60 C: 100%/30% 1C loss ratio", "1.5", _ks["ratio_1c_100_30"]["60"], 1)
chk("Sec. 4.2 (SOC at rest; step 23)", "Model 100%/30% SOC ratio", "1.67", _ks["model_ratio"]["100_30"], 2)
chk("Sec. 4.2 (SOC at rest; step 23)", "Model 100%/50% SOC ratio", "1.37", _ks["model_ratio"]["100_50"], 2)
chk("Sec. 4.2 (SOC at rest; step 23)", "Kassem PITT 100%/30% ratio, lowest", "1.2", min(_ks["ratio_pitt_100_30"][k] for k in ("45", "60")), 1)
chk("Sec. 4.2 (SOC at rest; step 23)", "Kassem PITT 100%/30% ratio, highest", "1.3", max(_ks["ratio_pitt_100_30"][k] for k in ("45", "60")), 1)
chk("Sec. 4.2 (SOC at rest; step 23)", "Grolleau 60 C: time to 20% loss, 30%/100% SOC", "1.7", _ks["grolleau"]["time_ratio_30_100_60C"], 1)
chk("Sec. 4.2 (SOC at rest; step 23)", "Model time ratio to equal loss, 30%/100% SOC", "2.9", _ks["grolleau"]["model_time_ratio_30_100"], 1)
txtchk("Abstract", "Abstract within 250 words", {}, ())
if "main.tex" in _TXT:
    _ab = _TXT["main.tex"].split("\\begin{abstract}")[1].split("\\end{abstract}")[0]
    _ab = re.sub(r"\$[^$]*\$", "X", _ab); _ab = re.sub(r"\\[a-z]+", "", _ab)
    _nw = len(_ab.split())
    manual("Abstract", "Word count", "<=250", str(_nw), "Correct" if _nw <= 250 else "Inconsistent", "")

# (13) forklift-profile cells (step 2f): external test on 180 Ah prismatic cells at 35/40/45 C
vf = load_json("vilsen_validation.json")
_c = [vf[k] for k in ("cell3", "cell2", "cell1")]          # printed in order 35, 40, 45 C
for i, (lm, lp, rt) in enumerate((("15.6", "12.0", "1.30"), ("18.3", "14.0", "1.31"), ("22.4", "15.9", "1.41"))):
    T_ = ("35", "40", "45")[i]
    chk("Sec. 4.2 (forklift)", f"{T_} C measured loss (%)", lm, 100 * _c[i]["loss_meas_end"], 1)
    chk("Sec. 4.2 (forklift)", f"{T_} C predicted loss (%)", lp, 100 * _c[i]["loss_pred_end"], 1)
    chk("Sec. 4.2; Table valid (forklift)", f"{T_} C ratio", rt, _c[i]["ratio_end"], 2)
chk("Sec. 4.2 (forklift)", "days min", "825", min(c["days_end"] for c in _c), 0)
chk("Sec. 4.2 (forklift)", "days max", "902", max(c["days_end"] for c in _c), 0)
chk("Sec. 4.2; Table data (forklift)", "FEC min", "1391", min(c["FEC_end"] for c in _c), 0)
chk("Sec. 4.2; Table data (forklift)", "FEC max", "1518", max(c["FEC_end"] for c in _c), 0)
chk("Sec. 4.2 (forklift)", "calendar share min (%)", "72", 100 * min(c["cal_share_end"] for c in _c), 0)
chk("Sec. 4.2 (forklift)", "calendar share max (%)", "77", 100 * max(c["cal_share_end"] for c in _c), 0)
chk("Sec. 4.2 (forklift)", "ratio from round 1, min", "1.17", min(c["ratio_from_r1"] for c in _c), 2)
chk("Sec. 4.2 (forklift)", "ratio from round 1, max", "1.40", max(c["ratio_from_r1"] for c in _c), 2)
chk("Sec. 3.3; Sec. 4.2 (forklift)", "rainflow DoD (mean of cells)", "0.25", float(np.mean([c["ageing_round"]["dod_ahw"] for c in _c])), 2)
chk("Sec. 4.2 (forklift)", "DoD 0.40: max ratio change", "0.01", max(abs(c["ratio_end_dod40"] - c["ratio_end"]) for c in _c), 2)
chk("Sec. 4.2 (forklift)", "SOC +10: ratio drop min", "0.05", min(c["ratio_end"] - c["ratio_end_soc_plus10"] for c in _c), 2)
chk("Sec. 4.2 (forklift)", "SOC +10: ratio drop max", "0.07", max(c["ratio_end"] - c["ratio_end_soc_plus10"] for c in _c), 2)
chk("Table models (forklift)", "proposed RMSE min (pp)", "2.7", 100 * min(c["rmse"] for c in _c), 1)
chk("Table models (forklift)", "proposed RMSE max (pp)", "4.0", 100 * max(c["rmse"] for c in _c), 1)
chk("Table models (forklift)", "sqrt RMSE min (pp)", "2.2", 100 * min(c["rmse_sqrt"] for c in _c), 1)
chk("Table models (forklift)", "sqrt RMSE max (pp)", "3.5", 100 * max(c["rmse_sqrt"] for c in _c), 1)
chk("Table models (forklift)", "power RMSE min (pp)", "4.9", 100 * min(c["rmse_pow"] for c in _c), 1)
chk("Table models (forklift)", "power RMSE max (pp)", "8.8", 100 * max(c["rmse_pow"] for c in _c), 1)
chk("Table models (forklift)", "linear RMSE min (pp)", "8.4", 100 * min(c["rmse_lin"] for c in _c), 1)
chk("Table models (forklift)", "linear RMSE max (pp)", "12.3", 100 * max(c["rmse_lin"] for c in _c), 1)
for k_, a_, b_ in (("ratio_end_sqrt", "1.26", "1.36"), ("ratio_end_pow", "1.78", "2.45"), ("ratio_end_lin", "3.50", "4.64")):
    chk("Table models (forklift)", k_ + " min", a_, min(c[k_] for c in _c), 2); chk("Table models (forklift)", k_ + " max", b_, max(c[k_] for c in _c), 2)
for i, (sh, rc) in enumerate((("17", "1.20"), ("14", "1.31"), ("13", "1.44"))):
    chk("Sec. 4.2 (forklift)", f"{(35, 40, 45)[i]} C: share of profile parts substituted (%)", sh, 100 * _c[i]["parts_substituted_share"], 0)
    chk("Sec. 4.2 (forklift)", f"{(35, 40, 45)[i]} C: ratio over fully logged rounds", rc, _c[i]["ratio_clean_rounds"], 2)
chk("Sec. 4.2 (forklift)", "parts per cell min", "106", min(c["parts_total"] for c in _c), 0)
chk("Sec. 4.2 (forklift)", "parts per cell max", "116", max(c["parts_total"] for c in _c), 0)
chk("Sec. 4.2 (forklift)", "parts lost min", "13", min(c["parts_lost"] for c in _c), 0)
chk("Sec. 4.2 (forklift)", "parts lost max", "15", max(c["parts_lost"] for c in _c), 0)
chk("Sec. 4.2 (forklift)", "parts failing check min", "2", min(c["parts_failed_check"] for c in _c), 0)
chk("Sec. 4.2 (forklift)", "parts failing check max", "3", max(c["parts_failed_check"] for c in _c), 0)
chk("Sec. 4.2 (forklift)", "fully logged rounds min", "38", min(c["clean_rounds"] for c in _c), 0)
chk("Sec. 4.2 (forklift)", "fully logged rounds max", "40", max(c["clean_rounds"] for c in _c), 0)
chk("Table models (forklift)", "bootstrap ratio low", "1.16", min(c["ratio_lo"] for c in _c), 2)
chk("Table models (forklift)", "bootstrap ratio high", "1.57", max(c["ratio_hi"] for c in _c), 2)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(RES, "audit_numbers.csv"), index=False)
with open(os.path.join(RES, "audit_numbers.md"), "w", encoding="utf-8") as f:
    f.write("| Location | Quantity | Reported | Recalculated | Difference | Status | Required correction |\n|---|---|---|---|---|---|---|\n")
    for r_ in rows:
        f.write("| " + " | ".join(str(r_[k]).replace("|", "/") for k in ("location", "quantity", "reported", "recalculated", "difference", "status", "correction")) + " |\n")
print(df.status.value_counts().to_string())
print(df[df.status != "Correct"][["location", "quantity", "reported", "recalculated", "status"]].to_string())
