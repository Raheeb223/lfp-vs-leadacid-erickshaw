"""Step 2b: external validation of the TUM-calibrated fade model on a different LFP cell (no refitting).

Data: Sadil et al., Mendeley Data doi:10.17632/47v5zdg4tw.1 (CC BY 4.0), article doi:10.3390/batteries8120282.
Commercial LiFeYPO4 cells (measured initial capacity 43-45 Ah) cycled at 5, 25 and 45 degC set temperature with
partial discharges either at constant current (C, ~26 A, 26.7 Ah) or with a WLTC-based drive-cycle current
(D, ~17.7 A mean, 31.1 Ah), CC-CV charge at ~20 A, and full reference discharges (~20 A to 2.8 V) every 27 cycles.
Only the pre-evaluated per-cycle file is used. The protocol is read from the data itself:
reference cycles are those that discharge more than 35 Ah.

The fade model (TUM fit, results/fade_fit.json) and its 351 bootstrap parameter sets are applied as they are.
Stress inputs per test are taken from the data: measured mean cell temperature, DoD = partial Ah / first reference
capacity, mean SOC = 1 - DoD/2, mean C-rate = mean of charge and discharge current / first reference capacity.
Loss is reported relative to the first reference test, because the cells had already done some cycles before it.
"""
import os
import numpy as np, pandas as pd
import fade_model as fm
from common import RAW, PROC, RES, load_json, save_json, savefig, plt, C, MK

SRC = os.path.join(RAW, "sadil_47v5zdg4tw", "Data_preevaluated_release.xlsx")
fit = load_json("fade_fit.json")
p_cal, p_cyc = np.array(fit["p_cal"]), np.array(fit["p_cyc"])
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
a_lin, p_pow = fit["a_lin"], np.array(fit["p_pow"])


def load_test(sheet):
    d = pd.read_excel(SRC, sheet, header=None).iloc[2:].reset_index(drop=True)
    n = d.iloc[:, :24].apply(pd.to_numeric, errors="coerce")
    df = pd.DataFrame(dict(cycle=n[0], Qd=n[4], Idis=n[3], Ich=n[11], Qc=n[13], Tmean=n[19],
                           time=pd.to_datetime(d[24], errors="coerce", dayfirst=True)))
    df = df[df.cycle >= 2].reset_index(drop=True)          # cycle 1 has no discharge
    df["t_h"] = (df.time - df.time.iloc[0]).dt.total_seconds() / 3600
    df["cumAh"] = df.Qd.cumsum()
    df["ref"] = df.Qd > 35
    # one capacity per reference block: the last cycle of each block of consecutive reference cycles
    blk = (df.ref != df.ref.shift()).cumsum()
    refs = df[df.ref].groupby(blk[df.ref]).tail(1)
    part = df[~df.ref & (df.Qd > 5)]
    return df, refs, part


def predict(pc, py, t_h, FEC, T, SOC, DoD, Cm):
    return fm.q_cal(pc, t_h, T, SOC) + fm.q_cyc(py, FEC, T, DoD, Cm)


rows, ck = [], []
for sheet in pd.ExcelFile(SRC).sheet_names:
    df, refs, part = load_test(sheet)
    mode = "CC" if sheet[0] == "C" else "WLTC"
    T_set = int(sheet[1:3]); rep = int(sheet[-1])
    Q0 = refs.Qd.iloc[0]
    DoD = part.Qd.median() / Q0
    SOC = 1 - DoD / 2
    Cm = 0.5 * (part.Ich.median() + part.Idis.median()) / Q0
    T = df.Tmean.iloc[5:].mean()
    t, FEC = refs.t_h.values, refs.cumAh.values / Q0
    meas = 1 - refs.Qd.values / Q0                         # loss relative to the first reference test
    q = predict(p_cal, p_cyc, t, FEC, T, SOC, DoD, Cm)
    pred = 1 - (1 - q) / (1 - q[0])
    qb = np.array([predict(b[:5], b[5:], t, FEC, T, SOC, DoD, Cm) for b in boot])
    pb = 1 - (1 - qb) / (1 - qb[:, :1])
    lo, hi = np.percentile(pb, [2.5, 97.5], axis=0)
    lin = a_lin * (FEC - FEC[0])
    pw = np.exp(p_pow[0]) * (FEC ** p_pow[1] - FEC[0] ** p_pow[1])
    qcal = fm.q_cal(p_cal, t, T, SOC); cal_share = (qcal[-1] - qcal[0]) / max(q[-1] - q[0], 1e-9)
    in_dom = 25 <= T_set <= 40
    rows.append(dict(test=sheet, mode=mode, T_set=T_set, rep=rep, T_meas=T, Q0_Ah=Q0, DoD=DoD, SOC_mean=SOC, Cm=Cm,
                     days=(t[-1] - t[0]) / 24, dFEC=FEC[-1] - FEC[0], n_checkups=len(t),
                     loss_meas=meas[-1], loss_pred=pred[-1], loss_pred_lo=lo[-1], loss_pred_hi=hi[-1],
                     loss_pow=pw[-1], loss_lin=lin[-1], calendar_share=cal_share, in_domain=in_dom,
                     rmse_model=np.sqrt(np.mean((meas - pred)[1:] ** 2)), rmse_pow=np.sqrt(np.mean((meas - pw)[1:] ** 2)),
                     rmse_lin=np.sqrt(np.mean((meas - lin)[1:] ** 2))))
    for i in range(len(t)):
        ck.append(dict(test=sheet, mode=mode, T_set=T_set, rep=rep, t_h=t[i] - t[0], dFEC=FEC[i] - FEC[0],
                       loss_meas=meas[i], loss_pred=pred[i], lo=lo[i], hi=hi[i], loss_pow=pw[i], loss_lin=lin[i]))

res = pd.DataFrame(rows); ck = pd.DataFrame(ck)
ck.to_csv(os.path.join(PROC, "sadil_checkups.csv"), index=False)
pd.set_option("display.width", 250)
print(res.round(4).to_string())

# fade multiplier implied by the in-domain tests (least squares on all their check-ups, loss scales linearly)
dom = ck[ck.test.isin(res[res.in_domain].test)]
m_impl = float(np.sum(dom.loss_meas * dom.loss_pred) / np.sum(dom.loss_pred ** 2))
per_test_m = (res.loss_meas / res.loss_pred).round(3).tolist()

# CC versus WLTC at 25 degC: loss per equivalent cycle and per day (replicate means)
r25 = res[res.T_set == 25]
cmp = {m: dict(loss_per_100FEC=float((g.loss_meas / g.dFEC * 100).mean()), loss_per_10days=float((g.loss_meas / g.days * 10).mean()),
               spread_per_100FEC=float((g.loss_meas / g.dFEC * 100).max() - (g.loss_meas / g.dFEC * 100).min()))
       for m, g in r25.groupby("mode")}
ind = res[res.in_domain]
summary = dict(
    source="Sadil et al., doi:10.17632/47v5zdg4tw.1 (CC BY 4.0)", tests=res.to_dict("records"),
    in_domain_rmse_model=float(np.sqrt(np.mean((dom.loss_meas - dom.loss_pred)[dom.dFEC > 0] ** 2))),
    in_domain_rmse_pow=float(np.sqrt(np.mean((dom.loss_meas - dom.loss_pow)[dom.dFEC > 0] ** 2))),
    in_domain_rmse_lin=float(np.sqrt(np.mean((dom.loss_meas - dom.loss_lin)[dom.dFEC > 0] ** 2))),
    in_domain_end_meas=ind.loss_meas.tolist(), in_domain_end_pred=ind.loss_pred.tolist(),
    in_domain_inside_band=int(((ind.loss_meas >= ind.loss_pred_lo) & (ind.loss_meas <= ind.loss_pred_hi)).sum()),
    n_in_domain=int(len(ind)), implied_multiplier_in_domain=m_impl, ratio_meas_pred=per_test_m, cc_vs_wltc_25C=cmp)
save_json(summary, "sadil_validation.json")
print({k: v for k, v in summary.items() if k != "tests"})

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1]))
col = {"CC": C["blue"], "WLTC": C["orange"]}
for (test, g), mk in zip(ck[ck.T_set == 25].groupby("test"), MK):
    m = g["mode"].iloc[0]; r = g.rep.iloc[0]
    ax[0].plot(g.dFEC, 100 * g.loss_meas, ls="none", marker=mk, ms=4, color=col[m], label=f"{m}, cell {r} (measured)")
    ax[0].plot(g.dFEC, 100 * g.loss_pred, color=col[m], lw=0.9, ls="-" if r == 1 else "--")
    ax[0].fill_between(g.dFEC, 100 * g.lo, 100 * g.hi, color=col[m], alpha=0.10, lw=0)
ax[0].set_xlabel("Equivalent full cycles since first check-up"); ax[0].set_ylabel("Capacity loss (%)")
ax[0].set_title("(a) 25 °C: measured vs predicted (no refit)")
ax[0].legend(frameon=False, fontsize=6.3, loc="upper left")
ax[0].text(0.98, 0.04, "lines: model; shading: bootstrap 95%", transform=ax[0].transAxes, ha="right", fontsize=6.3)

lo_ax, mx = 0.4, 15
xx = np.array([lo_ax, mx])
ax[1].plot(xx, xx, color=C["grey"], lw=0.7)
ax[1].plot(xx, 1.76 * xx, color=C["grey"], lw=0.7, ls="--")
ax[1].text(2.7, 6.0, "×1.76\n(survey-anchored)", fontsize=6, color=C["grey"], ha="right", va="center")
ax[1].text(7.2, 5.6, "1:1", fontsize=6, color=C["grey"], ha="left")
for _, r in res.iterrows():
    ec = col[r["mode"]]
    fc = ec if r.in_domain else "white"
    ax[1].errorbar(100 * r.loss_pred, 100 * r.loss_meas, xerr=[[100 * (r.loss_pred - r.loss_pred_lo)], [100 * (r.loss_pred_hi - r.loss_pred)]],
                   fmt={5: "v", 25: "o", 45: "^"}[r.T_set], color=ec, mfc=fc, ms=5, lw=0.7, capsize=1.5)
from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
ax[1].set_xscale("log"); ax[1].set_yscale("log")
ax[1].set_xlim(lo_ax, mx); ax[1].set_ylim(lo_ax, mx)
for a in (ax[1].xaxis, ax[1].yaxis):
    a.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10])); a.set_minor_locator(NullLocator())
    a.set_major_formatter(FormatStrFormatter("%g"))
ax[1].set_xlabel("Predicted loss at end of test (%)"); ax[1].set_ylabel("Measured loss at end of test (%)")
ax[1].set_title("(b) All tests, end of test")
from matplotlib.lines import Line2D
h = [Line2D([], [], marker=m, ls="none", color="k", mfc=f, ms=5) for m, f in (("o", "k"), ("^", "white"), ("v", "white"))]
h += [Line2D([], [], color=col[m], lw=3) for m in ("CC", "WLTC")]
ax[1].legend(h, ["25 °C (in domain)", "45 °C (outside)", "5 °C (outside)", "constant current", "WLTC drive cycle"],
             frameon=False, fontsize=6.3, loc="lower right")
fig.tight_layout(w_pad=1.0); savefig(fig, "fig04b_external_validation")
