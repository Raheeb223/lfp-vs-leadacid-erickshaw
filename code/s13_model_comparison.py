"""Step 13 (review 6): calibration error, external error and complexity of four fade models, side by side.

Models, all fitted on the TUM cell only and applied to the external data without refitting:
  linear throughput    q = a FEC                                   (1 parameter)
  power law            q = k FEC^z                                 (2 parameters)
  square-root form     calendar + cycle, both exponents fixed 0.5  (8 parameters; s02d)
  proposed             calendar + cycle, free exponents            (10 parameters; s02)
External data: Sadil et al. LiFeYPO4 cells at 25 degC (4 tests), University of Bath 280 Ah cell (700 cycles),
Bharathamani et al. e-rickshaw cells (end-of-life cycle counts; 3 cells that failed on capacity, 4th on power).
For the proposed model the bootstrap 95 % interval of the measured/predicted ratio is also reported.
The proposed-model numbers reproduce s02b, s02c and s02e (checked below with asserts).
"""
import os, sys
import numpy as np, pandas as pd
from scipy.optimize import brentq
import fade_model as fm
from common import RAW, PROC, RES, load_json, save_json

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)
fit = load_json("fade_fit.json"); sq = load_json("benchmark_sqrt.json")
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
P_PROP = (np.array(fit["p_cal"]), np.array(fit["p_cyc"]))
P_SQRT = (np.r_[sq["p_cal_sqrt"], 0.5], np.r_[sq["p_cyc_sqrt"], 0.5])
a_lin, p_pow = fit["a_lin"], np.array(fit["p_pow"])


def q_two(P, t_h, FEC, T, SOC, DoD, Cm):
    return fm.q_cal(P[0], t_h, T, SOC) + fm.q_cyc(P[1], FEC, T, DoD, Cm)


# ---------------------------------------------------------------- Sadil et al., in-domain tests (25 degC)
SRC = os.path.join(RAW, "sadil_47v5zdg4tw", "Data_preevaluated_release.xlsx")


def load_test(sheet):          # identical to s02b
    d = pd.read_excel(SRC, sheet, header=None).iloc[2:].reset_index(drop=True)
    n = d.iloc[:, :24].apply(pd.to_numeric, errors="coerce")
    df = pd.DataFrame(dict(cycle=n[0], Qd=n[4], Idis=n[3], Ich=n[11], Qc=n[13], Tmean=n[19],
                           time=pd.to_datetime(d[24], errors="coerce", dayfirst=True)))
    df = df[df.cycle >= 2].reset_index(drop=True)
    df["t_h"] = (df.time - df.time.iloc[0]).dt.total_seconds() / 3600
    df["cumAh"] = df.Qd.cumsum()
    df["ref"] = df.Qd > 35
    blk = (df.ref != df.ref.shift()).cumsum()
    refs = df[df.ref].groupby(blk[df.ref]).tail(1)
    part = df[~df.ref & (df.Qd > 5)]
    return df, refs, part


sad_res, sad_err = [], {m: [] for m in ("linear", "power", "sqrt", "proposed")}
sad_ratio = {m: [] for m in sad_err}; sad_boot = []
for sheet in pd.ExcelFile(SRC).sheet_names:
    if int(sheet[1:3]) != 25:
        continue
    df, refs, part = load_test(sheet)
    Q0 = refs.Qd.iloc[0]; DoD = part.Qd.median() / Q0; SOC = 1 - DoD / 2
    Cm = 0.5 * (part.Ich.median() + part.Idis.median()) / Q0; T = df.Tmean.iloc[5:].mean()
    t, FEC = refs.t_h.values, refs.cumAh.values / Q0
    meas = 1 - refs.Qd.values / Q0
    rel = lambda q: 1 - (1 - q) / (1 - q[0])
    preds = dict(linear=a_lin * (FEC - FEC[0]), power=np.exp(p_pow[0]) * (FEC ** p_pow[1] - FEC[0] ** p_pow[1]),
                 sqrt=rel(q_two(P_SQRT, t, FEC, T, SOC, DoD, Cm)), proposed=rel(q_two(P_PROP, t, FEC, T, SOC, DoD, Cm)))
    for m, p in preds.items():
        sad_err[m] += list((meas - p)[1:]); sad_ratio[m].append(meas[-1] / p[-1])
    qb = np.array([q_two((b[:5], b[5:]), t, FEC, T, SOC, DoD, Cm) for b in boot])
    pb = 1 - (1 - qb[:, -1]) / (1 - qb[:, 0])
    sad_boot.append(meas[-1] / pb)
sad = {m: dict(rmse=float(np.sqrt(np.mean(np.square(e)))), ratio_min=float(min(sad_ratio[m])), ratio_max=float(max(sad_ratio[m])))
       for m, e in sad_err.items()}
sb = np.concatenate(sad_boot)
sad["proposed"]["ratio_boot95"] = [float(np.percentile(np.array(sad_boot), 2.5, axis=1).min()), float(np.percentile(np.array(sad_boot), 97.5, axis=1).max())]
sv = load_json("sadil_validation.json")
assert abs(sad["proposed"]["rmse"] - sv["in_domain_rmse_model"]) < 1e-9 and abs(sad["power"]["rmse"] - sv["in_domain_rmse_pow"]) < 1e-9

# ---------------------------------------------------------------- University of Bath 280 Ah cell (hourly stepping, as s02c)
bv = load_json("bath280_validation.json")
h = pd.read_csv(os.path.join(PROC, "bath280_hourly.csv")); ck = pd.read_csv(os.path.join(PROC, "bath280_checkups.csv"))
Q0b = float(ck.Capacity_Ah.iloc[0]); DoDb, Cmb = bv["DoD"], bv["Cm"]
fec_h = (h.ah / (2 * Q0b)).to_numpy()
t_end = (h.t_h + 0.5).to_numpy()
idx = np.clip(np.searchsorted(t_end, ck.t_h.fillna(0).to_numpy()), 0, len(h) - 1)
pos = (ck.Total_cycles > 0).to_numpy(); meas_b = ck.loss_meas.to_numpy()


def bath_traj(pc, py):
    pc = np.atleast_2d(pc).T; py = np.atleast_2d(py).T
    n = pc.shape[1]; Qc = np.zeros(n); Qy = np.zeros(n); out = np.zeros((len(h), n))
    for i, r in enumerate(h.itertuples()):
        kc = np.exp(pc[0]) * np.exp(-pc[1] / fm.R_GAS * (1 / (r.T + 273.15) - 1 / fm.T_REF)) * (1 + pc[2] * np.clip(r.SOC, 0, 1) ** pc[3])
        Qc = fm.step_state(Qc, kc, r.dt_h, pc[4])
        if fec_h[i] > 0:
            ky = np.exp(py[0]) * np.exp(-py[1] / fm.R_GAS * (1 / (r.T + 273.15) - 1 / fm.T_REF)) * np.clip(1 + py[2] * (DoDb - 0.8), 1e-3, None) * np.exp(py[3] * (Cmb - 1))
            Qy = fm.step_state(Qy, ky, fec_h[i], py[4])
        out[i] = Qc + Qy
    return np.where(pos[:, None], out[idx], 0.0)


FECb = ck.FEC.to_numpy()
preds_b = dict(linear=a_lin * FECb, power=np.exp(p_pow[0]) * FECb ** p_pow[1],
               sqrt=bath_traj(P_SQRT[0], P_SQRT[1])[:, 0], proposed=bath_traj(P_PROP[0], P_PROP[1])[:, 0])
bath = {m: dict(rmse=float(np.sqrt(np.mean((meas_b[pos] - p[pos]) ** 2))), ratio_end=float(meas_b[-1] / p[-1])) for m, p in preds_b.items()}
qbb = bath_traj(boot[:, :5], boot[:, 5:])[-1]
bath["proposed"]["ratio_boot95"] = [float(meas_b[-1] / np.percentile(qbb, 97.5)), float(meas_b[-1] / np.percentile(qbb, 2.5))]
assert abs(bath["proposed"]["rmse"] - bv["rmse_model"]) < 1e-9 and abs(bath["power"]["rmse"] - bv["rmse_pow"]) < 1e-9

# ---------------------------------------------------------------- Bharathamani et al. e-rickshaw cells (end-of-life FEC)
bh = load_json("bharathamani_validation.json")
rows = [r for r in bh["rows"] if r["case"] == "clipped 0.2C"]


def fec_eol(P, dod, cyc_min, cm):
    f = lambda N: fm.q_cal(P[0], N * cyc_min / 60, 25.0, 1 - dod / 2) + fm.q_cyc(P[1], N * dod, 25.0, dod, cm) - 0.2
    return brentq(f, 1, 1e7) * dod


bhr = {m: [] for m in ("linear", "power", "sqrt", "proposed")}
for r in rows:
    bhr["linear"].append((0.2 / a_lin) / r["FEC_meas"])
    bhr["power"].append((0.2 / np.exp(p_pow[0])) ** (1 / p_pow[1]) / r["FEC_meas"])
    bhr["sqrt"].append(fec_eol(P_SQRT, r["DoD"], r["cycle_min"], r["C_rate"]) / r["FEC_meas"])
    bhr["proposed"].append(fec_eol(P_PROP, r["DoD"], r["cycle_min"], r["C_rate"]) / r["FEC_meas"])
bhar = {m: dict(pred_over_meas_min=float(min(v)), pred_over_meas_max=float(max(v))) for m, v in bhr.items()}
assert abs(bhar["proposed"]["pred_over_meas_min"] - min(bh["clipped 0.2C"]["ratio_pred_meas_cycles"])) < 1e-3
bhar["proposed"]["pred_over_meas_boot95"] = [float(min(r["N_pred_lo"] / r["N_meas"] for r in rows)), float(max(r["N_pred_hi"] / r["N_meas"] for r in rows))]

# ---------------------------------------------------------------- calibration-cell errors (from s02 / s02d)
prof = {p["profile"]: p for p in fit["profiles"]}
calib = dict(
    linear=dict(n_par=1, cv_cyc=fit["bl_lin_rmse_mean"], cv_cal=None, pv=[prof["PV"]["rmse_lin"], prof["PV+PRL"]["rmse_lin"]]),
    power=dict(n_par=2, cv_cyc=fit["bl_pow_rmse_mean"], cv_cal=None, pv=[prof["PV"]["rmse_pow"], prof["PV+PRL"]["rmse_pow"]]),
    sqrt=dict(n_par=8, cv_cyc=sq["cv_cyc_rmse_mean"], cv_cal=sq["cv_cal_rmse_mean"], pv=[sq["profiles_rmse"]["PV"], sq["profiles_rmse"]["PV+PRL"]]),
    proposed=dict(n_par=10, cv_cyc=fit["cv_cyc_rmse_mean"], cv_cal=fit["cv_cal_rmse_mean"], pv=[prof["PV"]["rmse_model_mid"], prof["PV+PRL"]["rmse_model_mid"]]),
)
table = []
for m in ("linear", "power", "sqrt", "proposed"):
    table.append(dict(model=m, **calib[m], sadil_rmse=sad[m]["rmse"], sadil_ratio=[sad[m]["ratio_min"], sad[m]["ratio_max"]],
                      bath_rmse=bath[m]["rmse"], bath_ratio=bath[m]["ratio_end"],
                      bhar_pred_over_meas=[bhar[m]["pred_over_meas_min"], bhar[m]["pred_over_meas_max"]]))
print(pd.DataFrame(table).to_string(index=False))
print("proposed bootstrap ratio intervals: Sadil", sad["proposed"]["ratio_boot95"], "Bath", bath["proposed"]["ratio_boot95"],
      "Bharathamani pred/meas", bhar["proposed"]["pred_over_meas_boot95"])
save_json(dict(table=table, sadil=sad, bath=bath, bharathamani=bhar), "model_comparison.json")
