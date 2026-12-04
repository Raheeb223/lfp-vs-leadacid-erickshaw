"""Step 2e: the e-rickshaw cycling test of Bharathamani et al. (2025) run through the fade model (no refitting).

Source: D.K. Bharathamani, M. Nagarajan, R. Subban, N. Sugumaran, Future Batteries 7 (2025) 100097,
doi:10.1016/j.fub.2025.100097 (open access, CC BY-NC-ND). Only numbers printed in the paper are used (no data file):
  - cells: IFR 32700 LFP, rated 6 Ah, measured 5.5 Ah (Table 2; Sec. Results)
  - protocol (Table 1): per mini-cycle 2 A for 30 s, 1 A for 30 min, 10 min rest; 6/7/8/9 mini-cycles per cycle
    (DoD 56.3/65.7/75.2/84.5 % of 5.5 Ah); then CC charge at 0.5 A to 3.65 V; cycle time 615/717.5/820/922.5 min;
    room temperature 25 +/- 2 degC; capacity check every 50 cycles
  - end of life: capacity below 80 % at a check, or below 2.65 V during the 2 A step
  - cycles to end of life: 1395, 1187, 1055, 875 (cell 4 failed on power at 84 % capacity)
  - "Ah turnover" is defined by their Eq. (1) as discharge Ah x cycles / initial capacity, i.e. equivalent full
    cycles (FEC); about 780 at end of life, 750-800 in the conclusions.
Stress inputs: T = 25 degC; DoD from Table 1; mean SOC = 1 - DoD/2; mean C-rate = mean of the 1 A cruise discharge
and the 0.5 A charge over 5.5 Ah (0.14C), clipped to the 0.2C calibration floor as in the life model (and unclipped
as a check). The 50-cycle capacity checks (about 2 % extra throughput) are ignored.
"""
import os
import numpy as np, pandas as pd
from scipy.optimize import brentq
import fade_model as fm
from common import RES, load_json, save_json

fit = load_json("fade_fit.json")
p_cal, p_cyc = np.array(fit["p_cal"]), np.array(fit["p_cyc"])
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))

Q0 = 5.5
CELLS = [  # cell, mini-cycles, DoD, cycle time (min), cycles to end of life, failure mode
    (1, 6, 0.563, 615.0, 1395, "capacity"),
    (2, 7, 0.657, 717.5, 1187, "capacity"),
    (3, 8, 0.752, 820.0, 1055, "capacity"),
    (4, 9, 0.845, 922.5, 875, "power (84 % capacity)"),
]
CM_RAW = 0.5 * (1.0 + 0.5) / Q0


def loss(pc, py, N, dod, cyc_min, cm):
    return fm.q_cal(pc, N * cyc_min / 60, 25.0, 1 - dod / 2) + fm.q_cyc(py, N * dod, 25.0, dod, cm)


def n_eol(pc, py, dod, cyc_min, cm, m=1.0):
    f = lambda N: m * loss(pc, py, N, dod, cyc_min, cm) - 0.2
    return brentq(f, 1, 1e7) if f(1e7) > 0 else np.inf


rows = []
for cell, k, dod, cyc_min, N_meas, mode in CELLS:
    for tag, cm in (("clipped 0.2C", max(CM_RAW, 0.2)), ("unclipped", CM_RAW)):
        N_pred = n_eol(p_cal, p_cyc, dod, cyc_min, cm)
        Nb = np.array([n_eol(b[:5], b[5:], dod, cyc_min, cm) for b in boot])
        lo, hi = np.percentile(Nb, [2.5, 97.5])
        L = loss(p_cal, p_cyc, N_meas, dod, cyc_min, cm)
        qc = fm.q_cal(p_cal, N_meas * cyc_min / 60, 25.0, 1 - dod / 2)
        rows.append(dict(cell=cell, mini_cycles=k, DoD=dod, cycle_min=cyc_min, C_rate=cm, case=tag, mode=mode,
                         N_meas=N_meas, FEC_meas=N_meas * dod, days_meas=N_meas * cyc_min / 1440,
                         N_pred=N_pred, N_pred_lo=lo, N_pred_hi=hi, FEC_pred=N_pred * dod,
                         loss_pred_at_N_meas=L, calendar_share=qc / L,
                         implied_mult=0.2 / L if mode == "capacity" else np.nan))
res = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(res.round(3).to_string(index=False))
summary = dict(source="Bharathamani et al. 2025, doi:10.1016/j.fub.2025.100097 (numbers from the paper)", Q0=Q0,
               C_rate_raw=CM_RAW, rows=res.to_dict("records"))
for tag, g in res.groupby("case"):
    cap = g[g["mode"] == "capacity"]
    summary[tag] = dict(implied_mult_cells123=cap.implied_mult.tolist(),
                        implied_mult_mean=float(cap.implied_mult.mean()),
                        ratio_pred_meas_cycles=(g.N_pred / g.N_meas).tolist(),
                        FEC_meas=g.FEC_meas.tolist(), FEC_pred=g.FEC_pred.tolist())
    print(tag, summary[tag])
save_json(summary, "bharathamani_validation.json")
