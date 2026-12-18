"""Step 20b: complete the SOC-ratio rows of Supplementary Table S19 (charging gain under the K2 100/50 % SOC-ratio range).

Step 20 computed only scheduled vs uncontrolled for nominal cells. This step adds scheduled vs uncontrolled with a
0.1C charge (U0.1) and the survey-anchored cells (all fade x1.76), with the same SOC re-parameterisation
(p_cal_for_ratio, copied from s20) and the same deterministic base-case simulation as the charging-condition rows of
step 14 (s14_review6.py, section d). The model ratio (1.37) must reproduce the base row of that table.

Output: results/socband_table.json
"""
import sys
import numpy as np
from common import load_json, save_json
from lifesim import sim_lfp, E_LFP_STD

sys.stdout.reconfigure(encoding="utf-8")
fit = load_json("fade_fit.json"); P_CAL = np.array(fit["p_cal"])
F_SURVEY = 1.76  # as in s14_review6.py
s20 = load_json("quality_hust_socband.json")["soc_ratio_band"]


def p_cal_for_ratio(P, R):
    """Same as s20: re-parameterise the calendar SOC factor so that k(100 %)/k(50 %) = R, keeping k(50 %) fixed."""
    P = np.atleast_2d(np.array(P, float)).copy(); s1, s2 = P[:, 2], P[:, 3]
    h = np.clip(((1 + s1) / R - 1) / s1, 1e-6, 0.999999)
    f0 = 1 + s1 * 0.5 ** s2; s2n = np.log(h) / np.log(0.5); f1 = 1 + s1 * h
    P[:, 3] = s2n; P[:, 0] = P[:, 0] + np.log(f0 / f1)
    return P


out = {}
for key in ("R1.23", "R1.37", "R1.69"):
    R = s20[key]["ratio_100_50"]
    pn = p_cal_for_ratio(P_CAL, R)[0]
    row = dict(ratio_100_50=R)
    for f, tag in ((1.0, "nominal"), (F_SURVEY, "survey-anchored")):
        U = sim_lfp(E_LFP_STD, 0.9, 0, p_cal=pn, f_cal=f, f_cyc=f)["first_life"][0]
        U1 = sim_lfp(E_LFP_STD, 0.9, 0, p_cal=pn, f_cal=f, f_cyc=f, c_rate_ch_lfp=0.1)["first_life"][0]
        S = sim_lfp(E_LFP_STD, 0.9, 1, p_cal=pn, f_cal=f, f_cyc=f)["first_life"][0]
        row[tag] = dict(life_U=float(U), life_U01=float(U1), life_S=float(S),
                        gain_S_vs_U=float(S / U - 1), gain_S_vs_U01=float(S / U1 - 1))
    out[key] = row
    print(key, {t: (round(100 * row[t]["gain_S_vs_U"]), round(100 * row[t]["gain_S_vs_U01"])) for t in ("nominal", "survey-anchored")})

# consistency with step 14 base row and step 20 deterministic gain
r6 = load_json("review6.json")["charging_conditions"]
base = {r["cells"]: r for r in r6 if r["condition"].startswith("Base")}
out["check"] = dict(
    model_ratio_vs_s14_base={t: [out["R1.37"][t]["gain_S_vs_U"], base[t]["gain_S_vs_U"], out["R1.37"][t]["gain_S_vs_U01"], base[t]["gain_S_vs_U01"]]
                             for t in ("nominal", "survey-anchored")},
    nominal_S_vs_U_vs_s20={k: [out[k]["nominal"]["gain_S_vs_U"], s20[k]["deterministic"]["nominal"]["gain"]] for k in ("R1.23", "R1.37", "R1.69")})
print(out["check"])
save_json(out, "socband_table.json")
