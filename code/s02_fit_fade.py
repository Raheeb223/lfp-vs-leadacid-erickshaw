"""Step 2: calibrate and cross-validate the LFP fade model on the TUM datasets.

Calibration domain (declared before fitting): static cycle tests with DoD >= 40 %,
mean C-rate <= 1C (the 1C/2C test is excluded as it shows an abrupt knee that a
power law cannot represent), temperatures 25-40 degC. Low-DoD tests (5-20 %) and
the 1C/2C test are reported as out-of-domain checks. The two dynamic PV
load-collective tests are never used in fitting (held-out validation).
"""
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from common import save_json, savefig, plt, C, LS, MK, SEED, RES
from tum_data import load_calendar, load_cycle, load_profiles
import fade_model as fm
import os

rng = np.random.default_rng(SEED)
cal = load_calendar()
cyc = load_cycle()
prof = load_profiles()
cal = cal[cal.t_h > 0].copy()
cyc["Cm"] = 0.5 * (cyc.C_ch + cyc.C_dis)
cyc_all = cyc[cyc.FEC > 0].copy()
in_dom = (cyc_all.DoD >= 0.4) & (cyc_all.Cm <= 1.0) & ~((cyc_all.C_ch == 1) & (cyc_all.C_dis == 2))
cyc_in = cyc_all[in_dom].copy()
cyc_out = cyc_all[~in_dom].copy()
print("in-domain cycle TPs:", sorted(cyc_in.key.unique()))
print("out-of-domain cycle TPs:", sorted(cyc_out.key.unique()))

# ---------------------------------------------------------------- calendar fit
P0_CAL = np.array([np.log(5e-4), 30e3, 2.0, 1.0, 0.5])
LB_CAL = [-20, 0, 0, 0.1, 0.2]; UB_CAL = [0, 150e3, 50, 5, 1.0]


def fit_cal(df, p0=P0_CAL):
    def r(p):
        return (1 - df.q_rel.values) - fm.q_cal(p, df.t_h.values, df.T_C.values, df.SOC.values)
    s = least_squares(r, p0, bounds=(LB_CAL, UB_CAL), loss="soft_l1", f_scale=0.01, x_scale="jac", max_nfev=20000)
    return s


sc = fit_cal(cal)
p_cal = sc.x
res_cal = (1 - cal.q_rel.values) - fm.q_cal(p_cal, cal.t_h.values, cal.T_C.values, cal.SOC.values)
print("calendar params", dict(zip(fm.CAL_NAMES, p_cal)), "RMSE %", 100 * np.sqrt(np.mean(res_cal ** 2)))

# leave-one-test-point-out CV (calendar)
cv_cal = []
for tp in cal.tp.unique():
    tr, te = cal[cal.tp != tp], cal[cal.tp == tp]
    p = fit_cal(tr, p_cal).x
    e = (1 - te.q_rel.values) - fm.q_cal(p, te.t_h.values, te.T_C.values, te.SOC.values)
    cv_cal.append(dict(tp=tp, T_C=te.T_C.iloc[0], SOC=te.SOC.iloc[0], rmse=np.sqrt(np.mean(e ** 2)), max_abs=np.max(np.abs(e)), end_err=e[-1]))
cv_cal = pd.DataFrame(cv_cal)
print(cv_cal.to_string())

# ---------------------------------------------------------------- cycle fit (calendar fixed)
P0_CYC = np.array([np.log(1e-3), 20e3, 0.5, 0.3, 0.6])
LB_CYC = [-25, -50e3, -1.2, -3, 0.2]; UB_CYC = [0, 150e3, 5, 3, 1.2]


def pred_total(pc, py, df):
    return fm.q_cal(pc, df.t_h.values, df.T_C.values, df.SOC.values) + fm.q_cyc(py, df.FEC.values, df.T_C.values, df.DoD.values, df.Cm.values)


def fit_cyc(df, pc, p0=P0_CYC):
    def r(p):
        return (1 - df.q_rel.values) - pred_total(pc, p, df)
    return least_squares(r, p0, bounds=(LB_CYC, UB_CYC), loss="soft_l1", f_scale=0.01, x_scale="jac", max_nfev=20000)


sy = fit_cyc(cyc_in, p_cal)
p_cyc = sy.x
res_cyc = (1 - cyc_in.q_rel.values) - pred_total(p_cal, p_cyc, cyc_in)
print("cycle params", dict(zip(fm.CYC_NAMES, p_cyc)), "RMSE %", 100 * np.sqrt(np.mean(res_cyc ** 2)))

# asymptotic 95 % CI from Jacobian (linearised), for reporting
def ci_from_jac(s, n):
    J = s.jac; dof = max(n - len(s.x), 1)
    s2 = np.sum(s.fun ** 2) / dof
    try:
        cov = np.linalg.pinv(J.T @ J) * s2
    except Exception:
        cov = np.full((len(s.x), len(s.x)), np.nan)
    return 1.96 * np.sqrt(np.diag(cov))

ci_cal = ci_from_jac(sc, len(cal)); ci_cyc = ci_from_jac(sy, len(cyc_in))

# leave-one-test-point-out CV (cycle, in-domain); calendar params refit without nothing (independent data)
cv_cyc = []
for k in cyc_in.key.unique():
    tr, te = cyc_in[cyc_in.key != k], cyc_in[cyc_in.key == k]
    p = fit_cyc(tr, p_cal, p_cyc).x
    e = (1 - te.q_rel.values) - pred_total(p_cal, p, te)
    cv_cyc.append(dict(key=k, rmse=np.sqrt(np.mean(e ** 2)), max_abs=np.max(np.abs(e)), end_err=e[-1], q_end=te.q_rel.values[-1]))
cv_cyc = pd.DataFrame(cv_cyc)
print(cv_cyc.to_string())

# out-of-domain errors with full-fit parameters
ood = []
for k in cyc_out.key.unique():
    te = cyc_out[cyc_out.key == k]
    e = (1 - te.q_rel.values) - pred_total(p_cal, p_cyc, te)
    ood.append(dict(key=k, rmse=np.sqrt(np.mean(e ** 2)), max_abs=np.max(np.abs(e)), end_err=e[-1], q_end=te.q_rel.values[-1]))
ood = pd.DataFrame(ood)
print(ood.to_string())

# ---------------------------------------------------------------- baselines (same LOTPO-CV)
def base_lin(df):  # throughput-only, linear
    x = df.FEC.values; y = 1 - df.q_rel.values
    return np.sum(x * y) / np.sum(x * x)

def base_pow(df):  # throughput-only power law
    s = least_squares(lambda p: (1 - df.q_rel.values) - np.exp(p[0]) * df.FEC.values ** p[1], [np.log(1e-3), 0.7], bounds=([-25, 0.1], [0, 1.5]))
    return s.x

bl = []
for k in cyc_in.key.unique():
    tr, te = cyc_in[cyc_in.key != k], cyc_in[cyc_in.key == k]
    a = base_lin(tr); pp = base_pow(tr)
    e1 = (1 - te.q_rel.values) - a * te.FEC.values
    e2 = (1 - te.q_rel.values) - np.exp(pp[0]) * te.FEC.values ** pp[1]
    bl.append(dict(key=k, rmse_lin=np.sqrt(np.mean(e1 ** 2)), rmse_pow=np.sqrt(np.mean(e2 ** 2))))
bl = pd.DataFrame(bl)
a_lin = base_lin(cyc_in); p_pow = base_pow(cyc_in)

# ---------------------------------------------------------------- held-out dynamic profiles
# Unknown DoD / C-rate distribution of the PV profiles: predict a band over DoD in [0.4, 1.0], Cm in [0.2, 1.0]
prof_out = []
for name, g in prof.groupby("profile"):
    g = g[g.FEC > 0]
    qc = fm.q_cal(p_cal, g.t_h.values, g.T_C.values, g.SOC.values)
    preds = []
    for dod in np.linspace(0.4, 1.0, 7):
        for cm in np.linspace(0.2, 1.0, 5):
            preds.append(qc + fm.q_cyc(p_cyc, g.FEC.values, g.T_C.values, dod, cm))
    preds = np.array(preds)
    lo, hi, mid = preds.min(0), preds.max(0), np.median(preds, 0)
    meas = 1 - g.q_rel.values
    inside = np.mean((meas >= lo - 0.005) & (meas <= hi + 0.005))
    e_mid = meas - mid
    e_lin = meas - a_lin * g.FEC.values
    e_pow = meas - np.exp(p_pow[0]) * g.FEC.values ** p_pow[1]
    prof_out.append(dict(profile=name, rmse_model_mid=np.sqrt(np.mean(e_mid ** 2)), end_err_mid=e_mid[-1], frac_inside_band=inside,
                         rmse_lin=np.sqrt(np.mean(e_lin ** 2)), rmse_pow=np.sqrt(np.mean(e_pow ** 2)), calendar_share_end=qc[-1] / meas[-1],
                         FEC_end=g.FEC.values[-1], t_end_h=g.t_h.values[-1], q_end=g.q_rel.values[-1]))
prof_out = pd.DataFrame(prof_out)
print(prof_out.to_string())

# ---------------------------------------------------------------- bootstrap over test points
B = 400
boot = []
cal_tps = cal.tp.unique(); cyc_keys = cyc_in.key.unique()
for b in range(B):
    tps = rng.choice(cal_tps, len(cal_tps), replace=True)
    dfc = pd.concat([cal[cal.tp == t] for t in tps])
    if dfc.T_C.nunique() < 2 or dfc.SOC.nunique() < 3:
        continue
    pc = fit_cal(dfc, p_cal).x
    ks = rng.choice(cyc_keys, len(cyc_keys), replace=True)
    dfy = pd.concat([cyc_in[cyc_in.key == k] for k in ks])
    if dfy.T_C.nunique() < 2 or dfy.DoD.nunique() < 2 or dfy.Cm.nunique() < 2:
        continue
    py = fit_cyc(dfy, pc, p_cyc).x
    boot.append(np.concatenate([pc, py]))
boot = np.array(boot)
np.save(os.path.join(RES, "fade_bootstrap.npy"), boot)
q = np.percentile(boot, [2.5, 97.5], axis=0)
print("bootstrap n =", len(boot))

out = dict(
    p_cal=p_cal, p_cyc=p_cyc, ci_cal_asym=ci_cal, ci_cyc_asym=ci_cyc,
    boot_lo=q[0], boot_hi=q[1], n_boot=len(boot),
    names=fm.CAL_NAMES + fm.CYC_NAMES,
    rmse_cal_fit=float(np.sqrt(np.mean(res_cal ** 2))), rmse_cyc_fit=float(np.sqrt(np.mean(res_cyc ** 2))),
    r2_cal=float(1 - np.sum(res_cal ** 2) / np.sum(((1 - cal.q_rel) - (1 - cal.q_rel).mean()) ** 2)),
    r2_cyc=float(1 - np.sum(res_cyc ** 2) / np.sum(((1 - cyc_in.q_rel) - (1 - cyc_in.q_rel).mean()) ** 2)),
    n_cal_points=len(cal), n_cal_tp=int(cal.tp.nunique()), n_cyc_points=len(cyc_in), n_cyc_tp=int(cyc_in.key.nunique()),
    cv_cal=cv_cal.to_dict("records"), cv_cyc=cv_cyc.to_dict("records"), ood=ood.to_dict("records"),
    baselines=bl.to_dict("records"), a_lin=a_lin, p_pow=p_pow, profiles=prof_out.to_dict("records"),
    cv_cal_rmse_mean=float(cv_cal.rmse.mean()), cv_cal_max=float(cv_cal.max_abs.max()),
    cv_cyc_rmse_mean=float(cv_cyc.rmse.mean()), cv_cyc_max=float(cv_cyc.max_abs.max()),
    bl_lin_rmse_mean=float(bl.rmse_lin.mean()), bl_pow_rmse_mean=float(bl.rmse_pow.mean()),
)
save_json(out, "fade_fit.json")

# ---------------------------------------------------------------- figures
# Fig 3: calendar fit
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.5))
cols = [C["blue"], C["orange"], C["green"], C["red"], C["purple"], C["sky"], C["black"]]
sel = ["TP_25°C,0%SOC", "TP_25°C,50%SOC", "TP_25°C,100%SOC", "TP_40°C,0%SOC", "TP_40°C,50%SOC", "TP_40°C,100%SOC", "TP_60°C,50%SOC"]
tt = np.linspace(1, cal.t_h.max(), 200)
for i, tp in enumerate(sel):
    g = cal[cal.tp == tp]
    lab = tp.replace("TP_", "").replace(",", ", ")
    ax[0].plot(g.t_h / 24 / 30.4, 100 * g.q_rel, MK[i % len(MK)], ms=3, color=cols[i], label=lab)
    ax[0].plot(tt / 24 / 30.4, 100 * (1 - fm.q_cal(p_cal, tt, g.T_C.iloc[0], g.SOC.iloc[0])), color=cols[i], ls=LS[i % len(LS)], lw=1)
ax[0].set_xlabel("Storage time (months)"); ax[0].set_ylabel("Relative capacity (%)"); ax[0].set_title("(a) Calendar ageing: data (markers) and fit (lines)")
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, ncol=4, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 0.0),
           title="Test points (markers: measured; lines: model)", title_fontsize=6.5)
m = (1 - cal.q_rel.values) * 100; pr_ = fm.q_cal(p_cal, cal.t_h.values, cal.T_C.values, cal.SOC.values) * 100
ax[1].scatter(m, pr_, s=6, color=C["blue"], alpha=0.7)
mx = max(m.max(), pr_.max()) * 1.05
ax[1].plot([0, mx], [0, mx], color=C["black"], lw=0.8, ls="--")
ax[1].set_xlabel("Measured capacity loss (%)"); ax[1].set_ylabel("Predicted capacity loss (%)")
ax[1].set_title(f"(b) Parity, RMSE = {100*out['rmse_cal_fit']:.2f} pp, $R^2$ = {out['r2_cal']:.3f}")
fig.tight_layout(rect=(0, 0.17, 1, 1)); savefig(fig, "fig03_calendar_fit")

# Fig 4: cycle fit in-domain + out-of-domain + profiles
fig, ax = plt.subplots(1, 3, figsize=(7.2, 4.5))
nice = lambda k: (k.replace("_50SOC", "").replace("25SOC_", "25% SOC, ").replace("75SOC_", "75% SOC, ").replace("_", " ")
                  .replace("DOD", "% DoD").replace("C ", "°C ", 1).replace("1C1C", "1C/1C").replace("1C2C", "1C/2C")
                  .replace("0.5C0.5C", "0.5C/0.5C").replace("0.2C0.2C", "0.2C/0.2C").replace(" CV", ", CC-CV"))
keys = ["40C_50SOC_100DOD_1C1C", "40C_50SOC_80DOD_1C1C", "40C_50SOC_40DOD_1C1C", "25C_50SOC_80DOD_1C1C", "25C_50SOC_100DOD_1C1C", "40C_50SOC_80DOD_0.5C0.5C", "40C_50SOC_80DOD_0.2C0.2C"]
for i, k in enumerate(keys):
    g = cyc_in[cyc_in.key == k]
    ff = np.linspace(1, g.FEC.max(), 150)
    gg = pd.DataFrame(dict(FEC=ff, t_h=ff * (1 / g.C_ch.iloc[0] + 1 / g.C_dis.iloc[0]), T_C=g.T_C.iloc[0], SOC=g.SOC.iloc[0], DoD=g.DoD.iloc[0], Cm=g.Cm.iloc[0]))
    ax[0].plot(g.FEC, 100 * g.q_rel, MK[i % len(MK)], ms=2.5, color=cols[i], label=nice(k))
    ax[0].plot(ff, 100 * (1 - pred_total(p_cal, p_cyc, gg)), color=cols[i], lw=1, ls=LS[i % len(LS)])
ax[0].set_xlabel("Full equivalent cycles"); ax[0].set_ylabel("Relative capacity (%)"); ax[0].set_title("(a) In-domain cycle tests")
LEG = dict(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.22), handletextpad=0.3, columnspacing=0.8)
ax[0].legend(ncol=1, **LEG)
for i, k in enumerate(sorted(cyc_out.key.unique())):
    g = cyc_out[cyc_out.key == k]
    p_ = pred_total(p_cal, p_cyc, g)
    ax[1].plot(g.FEC, 100 * g.q_rel, MK[i % len(MK)], ms=2.5, color=cols[i], label=nice(k))
    ax[1].plot(g.FEC, 100 * (1 - p_), color=cols[i], lw=1, ls=LS[i % len(LS)])
ax[1].set_xlabel("Full equivalent cycles"); ax[1].set_title("(b) Out-of-domain tests (not fitted)")
ax[1].legend(ncol=1, **LEG)
for i, (name, g) in enumerate(prof.groupby("profile")):
    g = g[g.FEC > 0]
    qc = fm.q_cal(p_cal, g.t_h.values, g.T_C.values, g.SOC.values)
    band = np.array([qc + fm.q_cyc(p_cyc, g.FEC.values, 40, d_, c_) for d_ in np.linspace(0.4, 1, 7) for c_ in np.linspace(0.2, 1, 5)])
    mo = g.t_h.values / 24 / 30.4
    ax[2].fill_between(mo, 100 * (1 - band.max(0)), 100 * (1 - band.min(0)), color=cols[i], alpha=0.2, lw=0)
    ax[2].plot(mo, 100 * g.q_rel, MK[i], ms=2.5, color=cols[i], label=f"{name} profile (measured)")
    ax[2].plot(mo, 100 * (1 - qc), color=cols[i], ls=":", lw=1)
ax[2].set_xlabel("Test time (months)"); ax[2].set_title("(c) Held-out dynamic PV profiles")
ax[2].legend(ncol=1, **LEG); ax[2].text(0.02, 0.04, "band: model prediction\ndotted: calendar part only", transform=ax[2].transAxes, fontsize=6)
fig.text(0.5, 0.005, "Markers: measured; lines: model (calendar + cycle terms). Panel (a) labels: temperature, DoD, charge/discharge C-rate.",
         ha="center", fontsize=6, color=C["grey"])
fig.tight_layout(rect=(0, 0.02, 1, 1)); savefig(fig, "fig04_cycle_fit")
print("done")
