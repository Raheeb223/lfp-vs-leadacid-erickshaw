"""Step 2c: second external test of the TUM-calibrated fade model (no refitting) on a large-format prismatic LFP cell.

Data: Gray R., Vagg C. (University of Bath), "280 Ah prismatic LFP cell: characterisation and aging data",
Zenodo, doi:10.5281/zenodo.20813753 (v2, CC BY 4.0), EU Horizon project TEMPEST. File aging.zip
(md5 cb9289ae4f109464c1ec930345672921), extracted to data/raw/bath280_zenodo20813753/aging/LIC_aging/.
The README states: 700 cycles at 1C (CC-CV charge, 0.05C cut-off) in blocks of 50 with a one-day rest after each
block; a 0.1C capacity test and pulse tests between blocks. Manufacturer not stated in the record.

Why this cell: 280 Ah prismatic LFP is the cell format sold for e-rickshaw and storage packs in South Asia, unlike
the 26650 cylindrical TUM cell used for calibration. Its ageing therefore tests the cell-to-cell transfer that the
field multiplier (1.76) and the Sadil multiplier (1.61) are meant to capture.

Method (identical in spirit to s02b): stress inputs are read from the data, the model is stepped hour by hour with
the virtual-time form, the 351 bootstrap parameter sets give a band, and nothing is refitted.
"""
import os, sys
import numpy as np, pandas as pd
import fade_model as fm
from common import RAW, PROC, RES, load_json, save_json, savefig, plt, C

sys.stdout.reconfigure(encoding="utf-8")
DIR = os.path.join(RAW, "bath280_zenodo20813753", "aging", "LIC_aging")
SRC = os.path.join(DIR, "LIC_aging_data.csv")
HOURLY = os.path.join(PROC, "bath280_hourly.csv")
SEGS = os.path.join(PROC, "bath280_segments.csv")
Q_NOM = 280.0


def preprocess():
    """One pass over the 1.1 GB raw file: hourly bins (time, Ah, T, SOC) and charge/discharge segments."""
    Q0 = pd.read_csv(os.path.join(DIR, "LIC_aging_analysed.csv")).Capacity_Ah.iloc[0]
    hb, sg = [], []
    carry_c, carry_reset, last_t, last_state, seg_off = 0.0, 0.0, None, None, 0
    for ch in pd.read_csv(SRC, chunksize=2_000_000):
        t = ch.time.to_numpy(); I = ch.current.to_numpy(); V = ch.voltage.to_numpy(); T = ch.midT.to_numpy()
        # duration represented by each sample: time to the next sample (last one: chunk-boundary carry)
        dt = np.diff(t, append=np.nan)
        dt[-1] = np.nanmedian(dt[:-1])             # last sample of a chunk: typical spacing
        dt = np.clip(dt, 0, None)
        dAh = I * dt / 3600.0                      # charge positive
        c = carry_c + np.cumsum(dAh)
        full = (V >= 3.645) & (I > 0) & (I < 0.06 * Q_NOM)
        cr = np.where(full, c, np.nan); cr[0] = carry_reset if not full[0] else c[0]
        c_reset = pd.Series(cr).ffill().to_numpy()
        soc = np.clip(1 + (c - c_reset) / Q0, 0, 1)
        carry_c, carry_reset = c[-1], c_reset[-1]
        b = np.floor(t / 3600).astype(int)
        df = pd.DataFrame(dict(b=b, dt=dt, ah=np.abs(dAh), Tdt=T * dt, Sdt=soc * dt,
                               ahd=np.clip(-dAh, 0, None), ahc=np.clip(dAh, 0, None)))
        hb.append(df.groupby("b").sum())
        # segments: discharge (-1), charge (+1), rest (0); threshold 1 A
        st = np.where(I < -1, -1, np.where(I > 1, 1, 0))
        new = np.r_[st[0] != last_state if last_state is not None else True, st[1:] != st[:-1]]
        sid = seg_off + np.cumsum(new) - (0 if new[0] else 1)
        seg_off = sid[-1]; last_state = st[-1]
        s = pd.DataFrame(dict(sid=sid, st=st, t=t, dt=dt, ah=np.abs(dAh), Idt=np.abs(I) * dt, Vmin=V, Vmax=V, Tdt=T * dt))
        sg.append(s.groupby("sid").agg(st=("st", "first"), t0=("t", "min"), t1=("t", "max"), dur=("dt", "sum"), ah=("ah", "sum"),
                                       Idt=("Idt", "sum"), Vmin=("Vmin", "min"), Vmax=("Vmax", "max"), Tdt=("Tdt", "sum")))
        last_t = t[-1]
        print(f"  t = {t[-1] / 86400:6.1f} d", flush=True)
    h = pd.concat(hb).groupby(level=0).sum()
    h = pd.DataFrame(dict(t_h=h.index + 0.5, dt_h=h.dt / 3600, ah=h.ah, ah_dis=h.ahd, ah_ch=h.ahc,
                          T=h.Tdt / h.dt, SOC=h.Sdt / h.dt)).reset_index(drop=True)
    s = pd.concat(sg).groupby(level=0).agg(st=("st", "first"), t0=("t0", "min"), t1=("t1", "max"), dur=("dur", "sum"),
                                           ah=("ah", "sum"), Idt=("Idt", "sum"), Vmin=("Vmin", "min"), Vmax=("Vmax", "max"), Tdt=("Tdt", "sum"))
    s["I_mean"] = s.Idt / s.dur.clip(lower=1e-9); s["T_mean"] = s.Tdt / s.dur.clip(lower=1e-9)
    s = s.drop(columns=["Idt", "Tdt"]).reset_index(drop=True)
    h.to_csv(HOURLY, index=False); s.to_csv(SEGS, index=False)
    return h, s


if not (os.path.exists(HOURLY) and os.path.exists(SEGS)):
    print("Preprocessing raw Bath data (one pass, ~1.1 GB) ...")
    preprocess()
h = pd.read_csv(HOURLY); s = pd.read_csv(SEGS)
ana = pd.read_csv(os.path.join(DIR, "LIC_aging_analysed.csv"))
Q0 = ana.Capacity_Ah.iloc[0]

# ---------------------------------------------------------------- protocol read from the data
dis = s[(s.st == -1) & (s.ah > 50)].copy()
dis["kind"] = np.where(dis.I_mean > 0.5 * Q_NOM, "1C", np.where(dis.I_mean < 0.2 * Q_NOM, "0.1C", "other"))
cyc = dis[dis.kind == "1C"]
chg = s[(s.st == 1) & (s.ah > 50) & (s.Vmax >= 3.64)]
ref = dis[dis.kind == "0.1C"].reset_index(drop=True)
ref["n_cycles_before"] = [int((cyc.t1 < t).sum()) for t in ref.t0]
# full capacity tests: complete 0.1C discharges to 2.50 V (the half discharges set 50 % SOC for the pulse test;
# one test after 250 cycles stopped at 2.74 V and is excluded)
ref["complete"] = (ref.ah > 0.85 * Q0) & (ref.Vmin < 2.51)
n_interrupted = int(((ref.ah > 0.85 * Q0) & ~ref.complete).sum())
ref = ref[ref.complete].groupby("n_cycles_before").tail(1).reset_index(drop=True)
DoD = float(np.median(cyc.ah) / Q0)
I_dis = float(np.median(cyc.I_mean)); I_ch_cc = float(np.median(chg.I_mean))
Cm = 0.5 * (I_dis + I_ch_cc) / Q0
print(f"1C discharges: {len(cyc)}, 0.1C reference discharges: {len(ref)}; DoD = {DoD:.3f}, Cm = {Cm:.3f}")
print(ref[["t0", "ah", "n_cycles_before", "T_mean"]].assign(t0_d=lambda d: d.t0 / 86400).round(2).to_string())

# check-up times: end of each 0.1C reference discharge matched to the analysed table by cycle count
ana["t_h"] = np.nan
for i, r in ana.iterrows():
    m = ref[ref.n_cycles_before == r.Total_cycles]
    if len(m):
        ana.loc[i, "t_h"] = m.t1.iloc[0] / 3600
ana["Q_own"] = [ref[ref.n_cycles_before == n].ah.iloc[0] if (ref.n_cycles_before == n).any() else np.nan for n in ana.Total_cycles]

# ---------------------------------------------------------------- model, stepped hourly (virtual time)
fit = load_json("fade_fit.json")
p_cal, p_cyc = np.array(fit["p_cal"]), np.array(fit["p_cyc"])
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
P = np.vstack([np.r_[p_cal, p_cyc], boot])                   # row 0 = point estimate
pc, py = P[:, :5].T, P[:, 5:].T
nP = P.shape[0]
Qc = np.zeros(nP); Qy = np.zeros(nP)
fec_h = (h.ah / (2 * Q0)).to_numpy()
qcal_t, qcyc_t = np.zeros((len(h), nP)), np.zeros((len(h), nP))
for i, r in enumerate(h.itertuples()):
    kc = np.exp(pc[0]) * np.exp(-pc[1] / fm.R_GAS * (1 / (r.T + 273.15) - 1 / fm.T_REF)) * (1 + pc[2] * np.clip(r.SOC, 0, 1) ** pc[3])
    Qc = fm.step_state(Qc, kc, r.dt_h, pc[4])
    if fec_h[i] > 0:
        ky = np.exp(py[0]) * np.exp(-py[1] / fm.R_GAS * (1 / (r.T + 273.15) - 1 / fm.T_REF)) * np.clip(1 + py[2] * (DoD - 0.8), 1e-3, None) * np.exp(py[3] * (Cm - 1))
        Qy = fm.step_state(Qy, ky, fec_h[i], py[4])
    qcal_t[i], qcyc_t[i] = Qc, Qy
q_t = qcal_t + qcyc_t
t_end = (h.t_h + 0.5).to_numpy()
idx = np.clip(np.searchsorted(t_end, ana.t_h.fillna(0).to_numpy()), 0, len(h) - 1)
ana["FEC"] = np.cumsum(fec_h)[idx]
# measured loss from the raw capacity tests; the published table is kept for comparison
ana["loss_meas"] = 1 - ana.Q_own / ana.Q_own.iloc[0]
ana["loss_published"] = 1 - ana.SoH
pub_diff = (ana.Q_own - ana.Capacity_Ah).abs()
ana["loss_pred"] = np.where(ana.Total_cycles == 0, 0.0, q_t[idx, 0])
ana["loss_pred_lo"], ana["loss_pred_hi"] = np.percentile(np.where(ana.Total_cycles.to_numpy()[:, None] == 0, 0, q_t[idx, 1:]), [2.5, 97.5], axis=1)
ana["cal_share"] = np.where(ana.Total_cycles == 0, np.nan, qcal_t[idx, 0] / np.maximum(q_t[idx, 0], 1e-12))
ana["T_block"] = np.nan
for i in range(1, len(ana)):
    m = (h.t_h > ana.t_h.iloc[i - 1]) & (h.t_h <= ana.t_h.iloc[i])
    ana.loc[ana.index[i], "T_block"] = float(np.average(h["T"][m], weights=h.dt_h[m]))
pd.set_option("display.width", 250)
print(ana.round(4).to_string())

pos = ana.Total_cycles > 0
m_impl = float(np.sum(ana.loss_meas[pos] * ana.loss_pred[pos]) / np.sum(ana.loss_pred[pos] ** 2))
m_end = float(ana.loss_meas.iloc[-1] / ana.loss_pred.iloc[-1])
# multiplier needed in the 2nd half only (excludes the early break-in and the 250->300 step)
late = ana.Total_cycles >= 300
d_meas = ana.loss_meas[late].iloc[-1] - ana.loss_meas[late].iloc[0]
d_pred = ana.loss_pred[late].iloc[-1] - ana.loss_pred[late].iloc[0]
# simple baselines fitted to TUM (no refit): linear and power law in FEC
a_lin, p_pow = fit["a_lin"], np.array(fit["p_pow"])
ana["loss_lin"] = a_lin * ana.FEC
ana["loss_pow"] = np.exp(p_pow[0]) * ana.FEC ** p_pow[1]
rmse = lambda a: float(np.sqrt(np.mean((ana.loss_meas[pos] - a[pos]) ** 2)))
# resistance growth (not modelled in the paper; reported for context)
r_growth = float(ana.Ohmic_res_Ohm.iloc[-1] / ana.Ohmic_res_Ohm.iloc[0] - 1)
r_min = float(ana.Ohmic_res_Ohm.min())
summary = dict(
    source="Gray & Vagg, Univ. of Bath, doi:10.5281/zenodo.20813753 (v2, CC BY 4.0)",
    cell="280 Ah prismatic LFP (TEMPEST 'LIC' cell), Q0(0.1C) = %.1f Ah" % Q0,
    n_1C_cycles=int(len(cyc)), n_checkups=int(ana.t_h.notna().sum()), days=float(ana.t_h.iloc[-1] / 24),
    FEC_end=float(ana.FEC.iloc[-1]), DoD=DoD, Cm=Cm, I_dis_A=I_dis, I_ch_cc_A=I_ch_cc,
    T_mean=float(np.average(h["T"], weights=h.dt_h)), T_block=ana.T_block.round(2).tolist(),
    SOC_mean=float(np.average(h.SOC, weights=h.dt_h)),
    loss_meas_end=float(ana.loss_meas.iloc[-1]), loss_pred_end=float(ana.loss_pred.iloc[-1]),
    loss_pred_end_lo=float(ana.loss_pred_lo.iloc[-1]), loss_pred_end_hi=float(ana.loss_pred_hi.iloc[-1]),
    inside_band=int(((ana.loss_meas >= ana.loss_pred_lo) & (ana.loss_meas <= ana.loss_pred_hi))[pos].sum()), n_pos=int(pos.sum()),
    multiplier_lsq=m_impl, multiplier_end=m_end, multiplier_late=float(d_meas / d_pred),
    cal_share_end=float(ana.cal_share.iloc[-1]),
    rmse_model=rmse(ana.loss_pred), rmse_lin=rmse(ana.loss_lin), rmse_pow=rmse(ana.loss_pow),
    capacity_own_vs_published_maxdiff_Ah=float(pub_diff.max()),
    published_mismatch_cycles=ana.Total_cycles[pub_diff > 0.01].tolist(),
    published_mismatch_Ah=(ana.Capacity_Ah - ana.Q_own)[pub_diff > 0.01].round(2).tolist(),
    n_interrupted_capacity_tests=n_interrupted,
    loss_published_end=float(ana.loss_published.iloc[-1]),
    R0_growth_end=r_growth, R0_min=r_min, R0_start=float(ana.Ohmic_res_Ohm.iloc[0]), R0_end=float(ana.Ohmic_res_Ohm.iloc[-1]),
    checkups=ana[["Total_cycles", "t_h", "FEC", "T_block", "loss_meas", "loss_pred", "loss_pred_lo", "loss_pred_hi", "Ohmic_res_Ohm"]].to_dict("records"))
save_json(summary, "bath280_validation.json")
ana.to_csv(os.path.join(PROC, "bath280_checkups.csv"), index=False)
print({k: v for k, v in summary.items() if k not in ("checkups",)})

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[1.3, 1]))
a = ax[0]
a.plot(ana.FEC, 100 * ana.loss_meas, "o", ms=4, color=C["blue"], label="measured (0.1C check-up)")
a.plot(ana.FEC, 100 * ana.loss_pred, color=C["blue"], lw=1.0, label="TUM model, no refit")
a.fill_between(ana.FEC, 100 * ana.loss_pred_lo, 100 * ana.loss_pred_hi, color=C["blue"], alpha=0.12, lw=0, label="bootstrap 95 %")
for m, ls in ((1.61, "--"), (1.76, ":")):
    a.plot(ana.FEC, 100 * m * ana.loss_pred, color=C["grey"], lw=0.8, ls=ls, label=f"model × {m}")
a.set_xlabel("Equivalent full cycles"); a.set_ylabel("Capacity loss (%)")
a.set_title("(a) 280 Ah prismatic LFP, 1C/1C full cycles")
a.legend(frameon=False, fontsize=6.3, loc="upper left")
a2 = a.twinx(); a2.step(ana.FEC, ana.T_block, where="pre", color=C["red"], lw=0.7, alpha=0.7)
a2.set_ylabel("Mean cell temperature in block (°C)", color=C["red"], fontsize=7); a2.tick_params(axis="y", colors=C["red"], labelsize=7)
a2.set_ylim(15, 45)
b = ax[1]
b.plot(ana.Total_cycles, 1e3 * ana.Ohmic_res_Ohm, "s-", ms=3.5, color=C["green"], lw=0.8)
b.set_xlabel("1C cycles"); b.set_ylabel("Ohmic resistance (mΩ)")
b.text(0.03, 0.95, "1C discharge pulse at 50 % SOC", transform=b.transAxes, fontsize=6.5, va="top")
b.set_title("(b) Resistance (not modelled in the paper)")
fig.tight_layout(w_pad=1.0); savefig(fig, "fig04c_external_bath280")
