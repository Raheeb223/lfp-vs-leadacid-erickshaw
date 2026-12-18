"""Machine-learning check of the LFP calendar-fade term on public data the model was NOT calibrated on.

Data (downloaded to data/external, read without extracting; see each folder's SOURCE.md):
  * Stanford/Sandia calendar study (Lam et al., Joule 2025; OSF DOI 10.17605/OSF.IO/JU325):
    K2 Energy LFP18650E and LFP18650P cells stored at 24/45/60/85 C and 50/100 % SOC for up to 7.8 years.
  * 228 Ah prismatic LFP calendar set (Mendeley Data, DOI 10.17632/dhr726bk6z.3, CC BY 4.0):
    six cells, 25-60 C, 30-100 % SOC, nine 7-day storage periods (used as an external test only).
  * TUM calendar set (Naumann et al. 2018; data/raw/tum_kxh42bfgtj), the paper's calibration data, 17 test points.

Models compared (all predict fractional capacity loss from storage time, temperature and SOC):
  M0  paper model  - the TUM-calibrated calendar term of fade_model.q_cal, applied unchanged (transfer test)
  M1  semi-empirical refit - same physics (Arrhenius x SOC x t^z), parameters refitted on the training fold
  M2  GPR          - Gaussian-process regression (Rasmussen & Williams 2006; scikit-learn), ARD RBF + white noise
  M3  hybrid       - M1 as the mean function plus a GPR on its residuals (Richardson et al. 2017; Lucu et al. 2020)

Validation: leave-one-temperature-out and leave-one-cell-type-out on the K2 cells (grouped by cell, so no cell
is in both training and test), and train-on-K2 / test-on-228 Ah (different maker, format and capacity).
"""
import io, json, os, re, sys, zipfile, collections
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.optimize import least_squares
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, save_json, load_json, savefig, plt, C, SEED, DHAKA_T_MONTHLY
import fade_model as fm

from ext_data import EXT, K2_ZIP, K2_IDS, A228_ZIP, MAX_PTS, load_k2, load_tum, load_228
P_CAL = np.array(load_json("fade_fit.json")["p_cal"])
rng = np.random.default_rng(SEED)


# ----------------------------------------------------------------------------------------------- models
def m0_paper(df):
    return fm.q_cal(P_CAL, df.t_d.to_numpy() * 24.0, df["T"].to_numpy(), df.SOC.to_numpy())


def _semi(p, t_d, T, SOC):
    lnA, Ea, beta, z = p
    k = np.exp(lnA - Ea / fm.R_GAS * (1 / (T + 273.15) - 1 / fm.T_REF) + beta * SOC)
    return k * (np.maximum(t_d, 0) / 365.25) ** z


def m1_fit(tr):
    f = lambda p: _semi(p, tr.t_d.values, tr["T"].values, tr.SOC.values) - tr.loss.values
    return least_squares(f, x0=[np.log(0.03), 3e4, 0.5, 0.5], bounds=([-12, 0, -5, 0.2], [2, 1.5e5, 5, 1.2])).x


def feats(df):
    return np.c_[np.sqrt(df.t_d.values / 365.25), 1000 / (df["T"].values + 273.15), df.SOC.values]


def gp_fit(X, y):
    k = ConstantKernel(1e-3, (1e-6, 1)) * RBF([0.5, 0.1, 0.3], (1e-2, 1e2)) + WhiteKernel(1e-5, (1e-8, 1e-2))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=SEED).fit(X, y)


def predict_all(tr, te):
    p1 = m1_fit(tr)
    out = {"M0 paper (TUM, no refit)": m0_paper(te), "M1 semi-empirical refit": _semi(p1, te.t_d.values, te["T"].values, te.SOC.values)}
    g2 = gp_fit(feats(tr), tr.loss.values)
    out["M2 GPR"] = g2.predict(feats(te))
    r_tr = tr.loss.values - _semi(p1, tr.t_d.values, tr["T"].values, tr.SOC.values)
    g3 = gp_fit(feats(tr), r_tr)
    out["M3 hybrid (M1 + GPR)"] = out["M1 semi-empirical refit"] + g3.predict(feats(te))
    return out, p1, g3


def score(te, preds):
    y = te.loss.values; t = te.t_d.values > 0
    return {k: dict(mae_pp=float(100 * np.mean(np.abs(v[t] - y[t]))), bias_pp=float(100 * np.mean(v[t] - y[t])), n=int(t.sum()))
            for k, v in preds.items()}


# ----------------------------------------------------------------------------------------------- run
k2 = load_k2(); a228 = load_228(); tum = load_tum()
print(f"K2: {k2.cell.nunique()} cells, {len(k2)} points; TUM: {tum.cell.nunique()} TPs, {len(tum)} points; "
      f"228Ah: {a228.cell.nunique()} cells, {len(a228)} points")
res = dict(data=dict(k2_cells=int(k2.cell.nunique()), k2_points=len(k2), tum_tps=int(tum.cell.nunique()), tum_points=len(tum),
                     a228_cells=int(a228.cell.nunique()), a228_points=len(a228)),
           folds={}, k2_spread={})

# cell-to-cell spread within a condition (quality distribution) at the last common RPT of each condition
for (ty, T, s), g in k2.groupby(["type", "T", "SOC"]):
    last = g.groupby("cell").t_d.max().min()
    at = g[g.t_d <= last].sort_values("t_d").groupby("cell").tail(1)
    res["k2_spread"][f"{ty} {T:.0f}C {100*s:.0f}%"] = dict(cells=int(len(at)), t_years=float(last / 365.25),
        loss_p10=float(100 * at.loss.quantile(.1)), loss_med=float(100 * at.loss.median()), loss_p90=float(100 * at.loss.quantile(.9)),
        ratio_p90_p10=float(at.loss.quantile(.9) / max(at.loss.quantile(.1), 1e-9)))

parity = []
for T in sorted(k2["T"].unique()):                                        # leave one temperature out
    tr, te = k2[k2["T"] != T], k2[k2["T"] == T]
    pr, _, _ = predict_all(tr, te); res["folds"][f"LOTO {T:.0f}C"] = score(te, pr)
    for k, v in pr.items():
        parity.append(pd.DataFrame(dict(model=k, fold=f"{T:.0f}C", y=te.loss.values, p=v)))
for ty in sorted(k2.type.unique()):                                       # leave one cell type out
    tr, te = k2[k2.type != ty], k2[k2.type == ty]
    pr, _, _ = predict_all(tr, te); res["folds"][f"LOCO {ty}"] = score(te, pr)
tr85 = k2[k2["T"] <= 60]                                                  # 85 C is far outside rickshaw use
pr, _, _ = predict_all(tr85, a228); res["folds"]["external 228Ah (train K2 24-60C)"] = score(a228, pr)
# leave one dataset out between the two long studies (M0 on TUM is in-sample: TUM is its calibration set)
pr, _, _ = predict_all(tum, tr85); res["folds"]["LODO train TUM -> test K2 24-60C"] = score(tr85, pr)
pr, _, _ = predict_all(tr85, tum); res["folds"]["LODO train K2 24-60C -> test TUM (M0 in-sample)"] = score(tum, pr)
# application model: pooled K2 (24-60 C) + TUM; external test on the 228 Ah cells
pool = pd.concat([tr85, tum], ignore_index=True)
pr, p1, g3 = predict_all(pool, a228); res["folds"]["external 228Ah (train pooled K2+TUM)"] = score(a228, pr)
a228_pred = a228.assign(**{k: v for k, v in pr.items()})
res["m1_params_pooled"] = dict(lnA=float(p1[0]), Ea_J_mol=float(p1[1]), beta_SOC=float(p1[2]), z=float(p1[3]))

# projection to rickshaw-relevant storage conditions with the hybrid model (+-95 % GP band) and the paper model
proj = []
for T in (25.0, 30.0, 35.0):
    for s in (0.5, 1.0):
        for y in (1, 2, 3, 5):
            d = pd.DataFrame(dict(t_d=[y * 365.25], T=[T], SOC=[s]))
            m1 = _semi(p1, d.t_d.values, d["T"].values, d.SOC.values)[0]
            mu, sd = g3.predict(feats(d), return_std=True)
            proj.append(dict(T=T, SOC=s, years=y, paper_pp=float(100 * m0_paper(d)[0]), hybrid_pp=float(100 * (m1 + mu[0])),
                             hybrid_lo_pp=float(100 * (m1 + mu[0] - 1.96 * sd[0])), hybrid_hi_pp=float(100 * (m1 + mu[0] + 1.96 * sd[0]))))
res["projection"] = proj

# external test of the SOC dependence (behind the scheduled-charging result): loss at 100 % over loss at 50 % SOC,
# same cell type, temperature and storage time, measured vs paper model. The common time tl is the earliest
# last check-up of any cell in either SOC group; each cell's loss is interpolated linearly in time to tl, because
# the two SOC groups were not checked on the same days (taking the last check-up before tl compared, e.g., the
# 50 % design-P cells at 6.7 y with the 100 % cells at 7.7 y; corrected in fix-v5).
soc_test = {}
for (ty, T), g in k2.groupby(["type", "T"]):
    tl = min(g[g.SOC == .5].groupby("cell").t_d.max().min(), g[g.SOC == 1.0].groupby("cell").t_d.max().min())
    med = {s: float(np.median([np.interp(tl, x.sort_values("t_d").t_d, x.sort_values("t_d").loss)
                               for _, x in g[g.SOC == s].groupby("cell")])) for s in (.5, 1.0)}
    d = pd.DataFrame(dict(t_d=[tl, tl], T=[T, T], SOC=[.5, 1.0])); pm = m0_paper(d)
    soc_test[f"{ty} {T:.0f}C"] = dict(t_years=float(tl / 365.25), loss50_pp=float(100 * med[.5]), loss100_pp=float(100 * med[1.0]),
                                      ratio_meas=float(med[1.0] / med[.5]), ratio_paper=float(pm[1] / pm[0]))
g = a228[(a228["T"] == 45) & (a228.t_d == 63)]
d = pd.DataFrame(dict(t_d=63.0, T=45.0, SOC=g.SOC.values))
soc_test["228Ah 45C 63D"] = dict(SOC=g.SOC.tolist(), loss_meas_pp=(100 * g.loss).tolist(), loss_paper_pp=(100 * m0_paper(d)).tolist())
res["soc_test"] = soc_test
res["dhaka_mean_ambient_C"] = float(DHAKA_T_MONTHLY.mean())
save_json(res, "ml_calendar.json")

for f, v in res["folds"].items():
    print(f"{f:38s} " + "  ".join(f"{k.split()[0]}={m['mae_pp']:.2f}pp(b{m['bias_pp']:+.2f})" for k, m in v.items()))
print("M1 params (pooled):", res["m1_params_pooled"])
for r in proj:
    if r["years"] in (2, 3):
        print(f"{r['T']:.0f}C SOC{100*r['SOC']:.0f} {r['years']}y: paper {r['paper_pp']:.1f}  hybrid {r['hybrid_pp']:.1f} [{r['hybrid_lo_pp']:.1f},{r['hybrid_hi_pp']:.1f}]")

# ----------------------------------------------------------------------------------------------- figure
par = pd.concat(parity)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
cols = [C["blue"], C["orange"], C["green"], C["red"]]
for i, m in enumerate(par.model.unique()):
    if m.startswith("M1"):
        continue                                   # M1 lies under M3 (same mean); its scores are in the JSON
    q = par[par.model == m]
    ax[0].scatter(100 * q.y, 100 * q.p, s=4, alpha=.35, color=cols[i], label=m)
ax[0].plot([0, 50], [0, 50], "k-", lw=.8); ax[0].set_xlim(0, 50); ax[0].set_ylim(0, 50)
ax[0].set_xlabel("Measured loss (%)"); ax[0].set_ylabel("Predicted loss (%)")
ax[0].set_title("(a) K2, leave one temperature out", fontsize=9); ax[0].legend(fontsize=6, markerscale=3)
for c, g in a228_pred.groupby("cell"):
    ax[1].plot(g.t_d, 100 * g.loss, "o", ms=3, color=C["blue"] if c != "B4" else C["red"])
    ax[1].plot(g.t_d, 100 * g["M3 hybrid (M1 + GPR)"], "-", lw=.8, color=C["green"])
    ax[1].plot(g.t_d, 100 * g["M0 paper (TUM, no refit)"], "--", lw=.8, color=C["orange"])
ax[1].set_xlabel("Nominal storage time (days)"); ax[1].set_ylabel("Capacity loss (%)")
ax[1].set_title("(b) 228 Ah cells: data (dots), hybrid (solid), paper (dashed)", fontsize=8)
pj = pd.DataFrame(proj); pj = pj[pj["T"] == 30.0]
for s, ls in ((0.5, "-"), (1.0, "--")):
    q = pj[pj.SOC == s]
    ax[2].fill_between(q.years, q.hybrid_lo_pp, q.hybrid_hi_pp, color=C["green"], alpha=.15)
    ax[2].plot(q.years, q.hybrid_pp, ls, color=C["green"], label=f"hybrid, {100*s:.0f}% SOC")
    ax[2].plot(q.years, q.paper_pp, ls, color=C["orange"], label=f"paper, {100*s:.0f}% SOC")
ax[2].set_xlabel("Storage time at 30 $^\\circ$C (years)"); ax[2].set_ylabel("Calendar loss (%)")
ax[2].set_title("(c) Projection, 95% GP band", fontsize=9); ax[2].legend(fontsize=6)
fig.tight_layout(); savefig(fig, "fig_ml_calendar")
