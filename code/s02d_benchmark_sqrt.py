"""Step 2d: benchmark against the square-root model form of the original TUM studies.

Naumann et al. (2018, 2020) describe calendar loss as proportional to sqrt(time) and cycle loss as proportional to
sqrt(FEC). Their published parameter values are not reproduced here. Instead, the same stress factors as in
fade_model.py are refitted with both exponents fixed at 0.5, under exactly the same leave-one-test-point-out
cross-validation (LOTPO-CV) and held-out dynamic-profile test as the free-exponent model of step 2. This isolates
the effect of the free exponents (z_c, z_y) relative to the established square-root form on the same data.
"""
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from common import save_json, load_json
from tum_data import load_calendar, load_cycle, load_profiles
import fade_model as fm

cal = load_calendar(); cal = cal[cal.t_h > 0].copy()
cyc = load_cycle(); cyc["Cm"] = 0.5 * (cyc.C_ch + cyc.C_dis)
cyc_all = cyc[cyc.FEC > 0].copy()
in_dom = (cyc_all.DoD >= 0.4) & (cyc_all.Cm <= 1.0) & ~((cyc_all.C_ch == 1) & (cyc_all.C_dis == 2))
cyc_in = cyc_all[in_dom].copy()
prof = load_profiles()
Z = 0.5


def full(p4):
    return np.r_[p4, Z]


def fit_cal(df, p0=(np.log(5e-4), 30e3, 2.0, 1.0)):
    r = lambda p: (1 - df.q_rel.values) - fm.q_cal(full(p), df.t_h.values, df.T_C.values, df.SOC.values)
    return least_squares(r, p0, bounds=([-20, 0, 0, 0.1], [0, 150e3, 50, 5]), loss="soft_l1", f_scale=0.01,
                         x_scale="jac", max_nfev=20000).x


def pred(pc, py, df):
    return (fm.q_cal(full(pc), df.t_h.values, df.T_C.values, df.SOC.values)
            + fm.q_cyc(full(py), df.FEC.values, df.T_C.values, df.DoD.values, df.Cm.values))


def fit_cyc(df, pc, p0=(np.log(1e-3), 20e3, 0.5, 0.3)):
    r = lambda p: (1 - df.q_rel.values) - pred(pc, p, df)
    return least_squares(r, p0, bounds=([-25, -50e3, -1.2, -3], [0, 150e3, 5, 3]), loss="soft_l1", f_scale=0.01,
                         x_scale="jac", max_nfev=20000).x


pc = fit_cal(cal)
py = fit_cyc(cyc_in, pc)
rm = lambda e: float(np.sqrt(np.mean(e ** 2)))
cv_cal = []
for tp in cal.tp.unique():
    tr, te = cal[cal.tp != tp], cal[cal.tp == tp]
    p = fit_cal(tr, pc)
    cv_cal.append(dict(tp=tp, rmse=rm((1 - te.q_rel.values) - fm.q_cal(full(p), te.t_h.values, te.T_C.values, te.SOC.values))))
cv_cyc = []
for k in cyc_in.key.unique():
    tr, te = cyc_in[cyc_in.key != k], cyc_in[cyc_in.key == k]
    p = fit_cyc(tr, pc, py)
    e = (1 - te.q_rel.values) - pred(pc, p, te)
    cv_cyc.append(dict(key=k, rmse=rm(e), max_abs=float(np.max(np.abs(e)))))
cv_cal, cv_cyc = pd.DataFrame(cv_cal), pd.DataFrame(cv_cyc)
prof_rmse = {}
for name, g in prof.groupby("profile"):
    g = g[g.FEC > 0]
    qc = fm.q_cal(full(pc), g.t_h.values, g.T_C.values, g.SOC.values)
    band = np.array([qc + fm.q_cyc(full(py), g.FEC.values, g.T_C.values, d, c)
                     for d in np.linspace(0.4, 1.0, 7) for c in np.linspace(0.2, 1.0, 5)])
    prof_rmse[name] = rm((1 - g.q_rel.values) - np.median(band, 0))

ref = load_json("fade_fit.json")
out = dict(p_cal_sqrt=list(pc), p_cyc_sqrt=list(py),
           cv_cal_rmse_mean=float(cv_cal.rmse.mean()), cv_cyc_rmse_mean=float(cv_cyc.rmse.mean()),
           cv_cyc_rmse_median=float(cv_cyc.rmse.median()), cv_cyc_max_abs=float(cv_cyc.max_abs.max()),
           profiles_rmse=prof_rmse,
           free_exponent_model=dict(cv_cal_rmse_mean=ref["cv_cal_rmse_mean"], cv_cyc_rmse_mean=ref["cv_cyc_rmse_mean"],
                                    cv_cyc_rmse_median=float(np.median([r["rmse"] for r in ref["cv_cyc"]])),
                                    profiles_rmse={r["profile"]: r["rmse_model_mid"] for r in ref["profiles"]}),
           cv_cyc=cv_cyc.to_dict("records"))
print({k: v for k, v in out.items() if k != "cv_cyc"})
save_json(out, "benchmark_sqrt.json")
