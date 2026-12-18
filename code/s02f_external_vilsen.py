"""Step 2f: external test of the TUM-calibrated fade model (no refitting) on 180 Ah prismatic LFP cells aged with a
forklift mission profile at 35, 40 and 45 degC.

Data: Vilsen S.B., Stroe D.-I. (Aalborg University), "Lithium-ion battery degradation dataset based on a realistic
forklift operation profile", Mendeley Data, doi:10.17632/yz4pttm73n.2 (CC BY 4.0); described in Data in Brief 52
(2024) 109861, doi:10.1016/j.dib.2023.109861. Files downloaded through the Mendeley public API with SHA-256 checks:
all 321 files (RPT.csv and Ageing.csv of every round), checked against the repository's SHA-256 hashes, in
data/raw/vilsen_forklift_yz4pttm73n/CellN/RoundNN/.

Protocol (from the article): each round = the two-week forklift profile (idle periods removed, current limited to
50 A, two parts) in a climatic chamber at 45 (cell 1), 40 (cell 2) or 35 degC (cell 3), then a reference performance
test (RPT) at 25 degC whose C/4 (45 A) discharge gives the capacity. 58, 58 and 53 rounds; some ageing parts and RPTs
were lost (article Table 2), but the cells were still subjected to them.

Reading the logger: samples are written when the current changes, and each value applies to the interval that ends
at its time stamp (weighting by the preceding interval closes the charge balance and matches the logged energy;
weighting by the following interval does not). Small backward time steps (sub-step restarts) are set to zero.

Stress inputs, all from the data:
- ageing: hourly time, throughput and cell temperature from each round's own ageing log; a lost part is replaced by
  the same part of round 1 (the profile is the same in every round, article limitation 2). SOC is coulomb counted
  from 90 % of the latest measured capacity, the level at which every RPT ends.
- RPT: hourly bins from the cell's own RPT file of that round (median RPT of the cell where the file was lost); SOC
  coulomb counted with zero at the end of the first discharge to 2.5 V.
- DoD of the ageing profile: Ah-weighted rainflow depth of the coulomb-counted SOC (10-min means); RPT hours use
  DoD = 1. Mean C-rate per hour = mean |I| / Q0 while current flows, clipped below at 0.2 as for the rickshaw duty.
FEC = throughput / (2 Q0), RPT included (as in the article's Fig. 5). Loss is counted from the round-00 RPT; because
the cells lost about 3 % in the first round (a step also seen in the article), a second comparison counts loss
from the round-01 RPT. Nothing is refitted.
"""
import os, sys, glob
import numpy as np, pandas as pd
import fade_model as fm
from common import RAW, PROC, RES, load_json, save_json, savefig, plt, C

sys.stdout.reconfigure(encoding="utf-8")
DIR = os.path.join(RAW, "vilsen_forklift_yz4pttm73n")
Q_NOM = 180.0
T_SET = {1: 45, 2: 40, 3: 35}
N_ROUNDS = {1: 58, 2: 58, 3: 53}
DOMAIN_T = (25, 40)


def read(path):
    d = pd.read_csv(path)
    t = d.Time.to_numpy(float)
    dt = np.diff(t, prepend=t[0]); dt[dt < 0] = 0          # value applies to the interval ending at its stamp
    return d, dt


def hourly(t_cum, dt, I, T, soc, dod):
    b = np.floor(t_cum / 3600).astype(int)
    on = np.abs(I) > 1
    df = pd.DataFrame(dict(b=b, dt=dt, ah=np.abs(I) * dt / 3600, Tdt=T * dt, Sdt=soc * dt,
                           Idt=np.abs(I) * dt * on, dton=dt * on))
    g = df.groupby("b").sum()
    return pd.DataFrame(dict(dt_h=g.dt / 3600, ah=g.ah, T=g.Tdt / g.dt.clip(lower=1e-9), SOC=g.Sdt / g.dt.clip(lower=1e-9),
                             I_on=g.Idt / g.dton.clip(lower=1e-9), DoD=dod)).reset_index(drop=True)


def rainflow_dod(soc_t, soc):
    """Ah-weighted rainflow depth of the SOC trace (10-min means), cycles deeper than 2 %."""
    s = pd.Series(soc, index=pd.to_datetime(soc_t, unit="s")).resample("10min").mean().interpolate().to_numpy()
    dx = np.sign(np.diff(s)); tp = [0] + [i for i in range(1, len(dx)) if dx[i] != dx[i - 1] and dx[i] != 0] + [len(s) - 1]
    stack, rng = [], []
    for v in s[tp]:
        stack.append(v)
        while len(stack) >= 3:
            X, Y = abs(stack[-1] - stack[-2]), abs(stack[-2] - stack[-3])
            if X < Y:
                break
            rng.append(Y); del stack[-3:-1]
    r = np.array(rng); r = r[r > 0.02]
    return float(np.sum(r ** 2) / np.sum(r)), float(np.median(r)), int(len(r))


def ageing_parts(cell, rnd):
    """raw arrays (I, T, V, dt, E_last) per logged part of one ageing round; {} if the file was lost"""
    p = os.path.join(DIR, f"Cell{cell}", f"Round{rnd:02d}", "Ageing.csv")
    if not os.path.exists(p):
        return {}
    d = pd.read_csv(p); out = {}
    for part, g in d.groupby("Part"):
        t = g.Time.to_numpy(float); dt = np.diff(t, prepend=t[0]); dt[dt < 0] = 0
        out[int(part)] = (g.Current.to_numpy(), g.Temperature.to_numpy(), g.Voltage.to_numpy(), dt, float(g.Energy.iloc[-1]))
    return out


def part_ok(x, ref):
    """a logged part is used only if it covers >= 95 % of the profile's time and discharge and its charge balance
    closes like the round-1 part (within 50 Ah)"""
    I, _, _, dt, _ = x; Ir, _, _, dtr, _ = ref
    dis = (-np.clip(I, None, 0) * dt).sum() / 3600; disr = (-np.clip(Ir, None, 0) * dtr).sum() / 3600
    net = (I * dt).sum() / 3600; netr = (Ir * dtr).sum() / 3600
    return dt.sum() >= 0.95 * dtr.sum() and dis >= 0.95 * disr and abs(net - netr) < 50


def ageing_round(parts, tpl, Q_now):
    """hourly stress of one round from its own logged parts; a lost part is replaced by the same part of round 1"""
    use = []
    for k in (1, 2):
        if k in parts and part_ok(parts[k], tpl[k]):
            use.append((parts[k], True))
        elif k in parts:                                  # truncated or unbalanced log: round-1 current, logged mean T
            I_, T_, V_, dt_, E_ = tpl[k]
            Tl = float(np.average(parts[k][1], weights=np.maximum(parts[k][3], 1e-9)))
            use.append(((I_, T_ - np.average(T_, weights=np.maximum(dt_, 1e-9)) + Tl, V_, dt_, E_), False))
        else:
            use.append((tpl[k], False))
    I = np.concatenate([u[0][0] for u in use]); T = np.concatenate([u[0][1] for u in use])
    V = np.concatenate([u[0][2] for u in use]); dt = np.concatenate([u[0][3] for u in use])
    t_cum = np.cumsum(dt)
    soc = 0.9 + np.cumsum(I * dt) / 3600 / Q_now        # every RPT ends at 90 % SOC
    dod, dod_med, n_cyc = rainflow_dod(t_cum, soc)
    h = hourly(t_cum, dt, I, T, soc, dod)
    info = dict(parts_logged=int(sum(u[1] for u in use)), hours=float(t_cum[-1] / 3600),
                ah_dis=float((-np.clip(I, None, 0) * dt).sum() / 3600), ah_ch=float((np.clip(I, 0, None) * dt).sum() / 3600),
                T_mean=float(np.average(T, weights=dt)), soc_min=float(soc.min()), soc_max=float(soc.max()),
                soc_mean=float(np.average(soc, weights=dt)), dod_ahw=dod, dod_median=dod_med, n_rainflow=n_cyc,
                I_dis_mean=float(np.average(-I[I < -1], weights=dt[I < -1])), I_ch_mean=float(np.average(I[I > 1], weights=dt[I > 1])),
                energy_check_Wh=float((V * I * dt).sum() / 3600), energy_logged_Wh=float(sum(u[0][4] for u in use)))
    return h, info


def rpt(cell, rnd):
    p = os.path.join(DIR, f"Cell{cell}", f"Round{rnd:02d}", "RPT.csv")
    if not os.path.exists(p):
        return None, np.nan, None
    d, dt = read(p)
    I = d.Current.to_numpy(); V = d.Voltage.to_numpy(); T = d.Temperature.to_numpy()
    st = np.where(I < -1, -1, np.where(I > 1, 1, 0)); sid = np.r_[0, np.cumsum(st[1:] != st[:-1])]
    s = pd.DataFrame(dict(sid=sid, st=st, I=I, V=V, ah=np.abs(I) * dt / 3600)).groupby("sid").agg(
        st=("st", "first"), I=("I", "median"), ah=("ah", "sum"), Vmin=("V", "min"))
    cap = s[(s.st == -1) & (s.I.between(-46, -44)) & (s.Vmin < 2.51) & (s.ah > 100)]
    Q45 = float(cap.ah.max()) if len(cap) else np.nan       # C/4 discharge from full (largest complete 45 A discharge)
    c = np.cumsum(I * dt) / 3600
    first_empty = np.argmax((V <= 2.501) & (I < 0))
    Qref = Q45 if np.isfinite(Q45) else Q_NOM
    soc = np.clip((c - c[first_empty]) / Qref, 0, 1)
    h = hourly(np.cumsum(dt), dt, I, T, soc, 1.0)
    return h, Q45, dict(hours=float(dt.sum() / 3600), ah=float(np.abs(I * dt).sum() / 3600))


# ---------------------------------------------------------------- build stress history and step the model
fit = load_json("fade_fit.json"); sq = load_json("benchmark_sqrt.json")
P = np.vstack([np.r_[fit["p_cal"], fit["p_cyc"]], np.load(os.path.join(RES, "fade_bootstrap.npy"))])
P_SQRT = np.r_[sq["p_cal_sqrt"], 0.5, sq["p_cyc_sqrt"], 0.5][None, :]
a_lin, p_pow = fit["a_lin"], np.array(fit["p_pow"])


def run(hist, Q0, Pm, dod_override=None):
    pc, py = Pm[:, :5].T, Pm[:, 5:].T
    n = Pm.shape[0]; Qc = np.zeros(n); Qy = np.zeros(n); out = np.zeros((len(hist), n)); outc = np.zeros((len(hist), n))
    for i, r in enumerate(hist.itertuples()):
        kc = fm.k_cal(pc, r.T, r.SOC)
        Qc = fm.step_state(Qc, kc, r.dt_h, pc[4])
        fec = r.ah / (2 * Q0)
        if fec > 0:
            dod = r.DoD if dod_override is None or r.DoD >= 1 else dod_override
            Cm = max(r.I_on / Q0, 0.2)
            Qy = fm.step_state(Qy, fm.k_cyc(py, r.T, dod, Cm), fec, py[4])
        out[i] = Qc + Qy; outc[i] = Qc
    return out, outc


cells, summary, rows = {}, {}, []
for cell in (1, 2, 3):
    h0, Q0, _ = rpt(cell, 0)
    tpl = ageing_parts(cell, 1)
    rpts = {r: rpt(cell, r) for r in range(1, N_ROUNDS[cell] + 1)}
    med_rpt = next(v[0] for v in rpts.values() if v[0] is not None)
    seq, marks, Q_now, infos = [h0], [], Q0, []
    for r in range(1, N_ROUNDS[cell] + 1):
        pr = ageing_parts(cell, r)
        a, inf = ageing_round(pr, tpl, Q_now)
        inf["parts_on_file"] = len(pr)   # SOC scaled to the capacity held at the round start
        inf["round"] = r; infos.append(inf)
        hr, Qr, _ = rpts[r]
        seq += [a, hr if hr is not None else med_rpt]
        marks.append((r, sum(len(x) for x in seq), Qr))
        if np.isfinite(Qr):
            Q_now = Qr
        print(f"  cell {cell} round {r}: parts logged {inf['parts_logged']}, T {inf['T_mean']:.1f}, Ah {inf['ah_dis']:.0f}", flush=True)
    rinfo = pd.DataFrame(infos)
    info = {k: float(rinfo[k].mean()) for k in rinfo.columns if k not in ("round", "parts_logged")}
    info.update(parts_substituted=int((2 - rinfo.parts_logged).sum()), parts_on_file=int(rinfo.parts_on_file.sum()), rounds_without_log=int((rinfo.parts_logged == 0).sum()),
                T_round_min=float(rinfo.T_mean.min()), T_round_max=float(rinfo.T_mean.max()),
                ah_dis_round_min=float(rinfo.ah_dis[rinfo.parts_logged == 2].min()), ah_dis_round_max=float(rinfo.ah_dis[rinfo.parts_logged == 2].max()),
                dod_round_min=float(rinfo.dod_ahw.min()), dod_round_max=float(rinfo.dod_ahw.max()),
                soc_min_all=float(rinfo.soc_min.min()), energy_err_max_Wh=float((rinfo.energy_check_Wh - rinfo.energy_logged_Wh).abs()[rinfo.parts_logged == 2].max()))
    rinfo.to_csv(os.path.join(PROC, f"vilsen_cell{cell}_rounds.csv"), index=False)
    hist = pd.concat(seq, ignore_index=True)
    q, qc = run(hist, Q0, P)
    q_sq, _ = run(hist, Q0, P_SQRT)
    q_edge, _ = run(hist, Q0, P[:1], dod_override=0.4)
    # SOC sensitivity: ageing SOC anchored 10 points higher (the field SOC in the data article spans about 55-100 %)
    ag = np.zeros(len(hist), bool); pos_ = len(h0)
    for x in seq[1:]:
        if "DoD" in x and float(x.DoD.iloc[0]) < 1: ag[pos_:pos_ + len(x)] = True
        pos_ += len(x)
    hist_hi = hist.copy(); hist_hi.loc[ag, "SOC"] = np.clip(hist_hi.SOC[ag] + 0.1, 0, 1)
    q_soc, _ = run(hist_hi, Q0, P[:1])
    fec_cum = np.cumsum(hist.ah / (2 * Q0)).to_numpy(); t_cum = np.cumsum(hist.dt_h).to_numpy()
    ck = pd.DataFrame([dict(round=r, idx=i - 1, Q=Qr) for r, i, Qr in marks])
    ck = pd.concat([pd.DataFrame([dict(round=0, idx=len(h0) - 1, Q=Q0)]), ck], ignore_index=True)
    ck["FEC"] = fec_cum[ck.idx]; ck["days"] = t_cum[ck.idx] / 24
    ck["loss_meas"] = 1 - ck.Q / Q0
    ck["pred"] = q[ck.idx, 0]; ck["lo"], ck["hi"] = np.percentile(q[ck.idx, 1:], [2.5, 97.5], axis=1)
    ck["cal_share"] = qc[ck.idx, 0] / np.maximum(q[ck.idx, 0], 1e-12)
    ck["pred_soc10"] = q_soc[ck.idx, 0]; ck["pred_sqrt"] = q_sq[ck.idx, 0]; ck["pred_dod40"] = q_edge[ck.idx, 0]
    ck["pred_lin"] = a_lin * ck.FEC; ck["pred_pow"] = np.exp(p_pow[0]) * ck.FEC ** p_pow[1]
    ck.loc[ck["round"] == 0, ["pred", "lo", "hi", "pred_sqrt", "pred_dod40", "pred_soc10", "pred_lin", "pred_pow"]] = 0.0
    m = ck[ck["round"] > 0].dropna(subset=["Q"])
    last = m.iloc[-1]
    # second comparison: loss counted from the round-01 RPT (excludes the first-round step)
    r1 = ck[ck["round"] == 1].iloc[0]
    inc_meas = (r1.Q - last.Q) / Q0; inc_pred = last.pred - r1.pred
    rm = lambda col: float(np.sqrt(np.mean((m.loss_meas - m[col]) ** 2)))
    # comparison without imputed stress: only rounds whose two ageing parts were logged and passed the checks, with
    # measured check-ups before and after; measured and predicted loss increments summed over those rounds
    clean = set(rinfo["round"][rinfo.parts_logged == 2].astype(int))
    ckr = ck.set_index("round")
    inc_m = inc_p = 0.0; n_clean = 0
    for r in sorted(clean):
        if r - 1 in ckr.index and np.isfinite(ckr.Q.get(r - 1, np.nan)) and np.isfinite(ckr.Q.get(r, np.nan)) and r > 1:
            inc_m += (ckr.Q[r - 1] - ckr.Q[r]) / Q0; inc_p += ckr.pred[r] - ckr.pred[r - 1]; n_clean += 1
    n_sub = int((2 - rinfo.parts_logged).sum()); n_parts = 2 * int(N_ROUNDS[cell])
    s = dict(T_set=T_SET[cell], T_cell_ageing=info["T_mean"], ageing_round=info,
             Q0_C4=Q0, rounds=int(N_ROUNDS[cell]), checkups=int(len(m)),
             missing_rpt=[int(r) for r in range(1, N_ROUNDS[cell] + 1) if not np.isfinite(rpts[r][1])],
             FEC_end=float(last.FEC), days_end=float(last.days), FEC_per_round=float(last.FEC / last["round"]),
             loss_meas_end=float(last.loss_meas), loss_pred_end=float(last.pred), lo_end=float(last.lo), hi_end=float(last.hi),
             ratio_end=float(last.loss_meas / last.pred), ratio_lo=float(last.loss_meas / last.hi), ratio_hi=float(last.loss_meas / last.lo),
             multiplier_lsq=float(np.sum(m.loss_meas * m.pred) / np.sum(m.pred ** 2)),
             inside_band=int(((m.loss_meas >= m.lo) & (m.loss_meas <= m.hi)).sum()),
             cal_share_end=float(last.cal_share),
             loss_round1=float(r1.loss_meas), pred_round1=float(r1.pred),
             inc_meas_from_r1=float(inc_meas), inc_pred_from_r1=float(inc_pred), ratio_from_r1=float(inc_meas / inc_pred),
             rmse=rm("pred"), rmse_sqrt=rm("pred_sqrt"), rmse_pow=rm("pred_pow"), rmse_lin=rm("pred_lin"),
             ratio_end_sqrt=float(last.loss_meas / last.pred_sqrt), ratio_end_pow=float(last.loss_meas / last.pred_pow),
             ratio_end_lin=float(last.loss_meas / last.pred_lin),
             ratio_end_soc_plus10=float(last.loss_meas / last.pred_soc10),
             pred_end_dod40=float(last.pred_dod40), ratio_end_dod40=float(last.loss_meas / last.pred_dod40),
             parts_total=n_parts, parts_lost=int(n_parts - rinfo.parts_on_file.sum()),
             parts_failed_check=int(n_sub - (n_parts - rinfo.parts_on_file.sum())), parts_substituted_share=float(n_sub / n_parts),
             clean_rounds=n_clean, ratio_clean_rounds=float(inc_m / inc_p),
             domain=("cycle term: DoD %.2f below the 0.40 floor; T %s" % (info["dod_ahw"], "inside 25-40 degC" if T_SET[cell] <= 40 else "above 40 degC")))
    summary[f"cell{cell}"] = s; cells[cell] = ck
    print(f"Cell {cell} ({T_SET[cell]} degC): Q0 {Q0:.1f} Ah, {len(m)} check-ups, FEC {last.FEC:.0f}, {last.days:.0f} d; "
          f"loss meas {100*last.loss_meas:.2f}% pred {100*last.pred:.2f}% [{100*last.lo:.2f}-{100*last.hi:.2f}] ratio {s['ratio_end']:.2f}; "
          f"from r1: {s['ratio_from_r1']:.2f}; RMSE {100*s['rmse']:.2f} (sqrt {100*s['rmse_sqrt']:.2f}, pow {100*s['rmse_pow']:.2f}); "
          f"clean rounds {s['clean_rounds']} ratio {s['ratio_clean_rounds']:.2f}; substituted {s['parts_substituted_share']:.3f}; "
          f"cal share {s['cal_share_end']:.2f}; DoD {info['dod_ahw']:.2f}; DoD0.4 ratio {s['ratio_end_dod40']:.2f}")
    print("   ageing (mean over rounds):", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()})
    ck.assign(cell=cell).to_csv(os.path.join(PROC, f"vilsen_cell{cell}_checkups.csv"), index=False)

summary["source"] = "Vilsen & Stroe, Mendeley Data doi:10.17632/yz4pttm73n.2 (CC BY 4.0); Data in Brief 52 (2024) 109861"
save_json(summary, "vilsen_validation.json")

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[1.3, 1]))
col = {1: C["red"], 2: C["orange"], 3: C["blue"]}
a = ax[0]
for cell, ck in cells.items():
    m = ck.dropna(subset=["Q"])
    a.plot(m.FEC, 100 * m.loss_meas, "o", ms=2.6, color=col[cell], label=f"cell {cell}, {T_SET[cell]} °C chamber")
    a.plot(ck.FEC, 100 * ck.pred, color=col[cell], lw=1.0)
    a.fill_between(ck.FEC, 100 * ck.lo, 100 * ck.hi, color=col[cell], alpha=0.12, lw=0)
a.set_xlabel("Equivalent full cycles (RPT included)"); a.set_ylabel("Capacity loss (%)")
a.set_title("(a) 180 Ah prismatic LFP, forklift profile")
a.legend(frameon=False, fontsize=6.3, loc="upper left")
a.text(0.98, 0.03, "markers: measured (C/4 at 25 °C)\nlines: TUM model, no refit; band: bootstrap 95 %", transform=a.transAxes,
       fontsize=6, ha="right", va="bottom")
b = ax[1]
for cell, ck in cells.items():
    m = ck[(ck["round"] > 0)].dropna(subset=["Q"])
    b.plot(m.FEC, m.loss_meas / m.pred, "-", lw=0.9, color=col[cell], label=f"cell {cell}")
    r1 = ck[ck["round"] == 1].iloc[0]
    mm = m[m["round"] > 1]
    b.plot(mm.FEC, (r1.Q - mm.Q) / ck.Q.iloc[0] / (mm.pred - r1.pred), ":", lw=0.9, color=col[cell])
b.axhline(1, color=C["grey"], lw=0.6)
b.set_xlabel("Equivalent full cycles"); b.set_ylabel("Measured / predicted loss")
b.set_title("(b) Ratio (solid: from round 0; dotted: from round 1)")
b.set_ylim(0, 2.5)
fig.tight_layout(w_pad=1.0); savefig(fig, "fig04d_external_vilsen")
