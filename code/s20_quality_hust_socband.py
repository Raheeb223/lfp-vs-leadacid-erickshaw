"""Step 20 (restructure v4): four analyses that use the new external data.

(a) HUST cycle test (Ma et al., EES 2022; Mendeley doi:10.17632/nsc7hnsg4s.2, CC BY 4.0). 77 A123-type 1.1 Ah LFP cells
    cycled at 30 C to 24-28 % loss. For each cell the unchanged TUM model and the square-root (fixed-exponent) form
    predict the number of cycles to the cell's own final loss; measured / predicted is reported. The cells charge at
    about 5C, far outside the 0.2-1C calibration domain, so predictions are given with the mean C-rate clipped to 1C
    (calibration edge) and extrapolated with the fitted C-rate term. Cells are grouped by the file-name prefix
    (group-n); the meaning of the groups is not documented in the files and is not interpreted here.
(b) Cell-quality distribution from data. Measured / predicted loss ratios (unchanged TUM model) of every external cell
    group tested at or below 40 C: TUM calibration cell (1.0), 280 Ah cell, Sadil 25 C cells, Stanford K2 design E and
    design P (24 C, 50 and 100 % SOC; one ratio per cell at its last check-up), 228 Ah cell at 25 C, e-rickshaw test
    cells. Each group has equal weight; a sample picks a group, then one member. Sensitivity: 45 C points added (Sadil
    45 C, K2 45 C, 228 Ah 45 C cells). HUST is out of domain and is excluded. The Monte Carlo is rerun with this
    distribution and, on the same samples, with the uniform 1.0-2.5 range.
(c) Scheduled-charging gain with the SOC penalty set by the K2 measured 100 %/50 % loss ratios (min-max of the four
24/45 C pairs, time-matched, from step 19; model 1.37).
    The SOC exponent s2 of each bootstrap set is changed so that (1+s1)/(1+s1*0.5^s2) equals the target ratio, and
    ln_ac is shifted so that the rate at 50 % SOC is unchanged. The ratio between 100 % and 25 % SOC, which K2 does not
    test, changes with it and is reported.
(d) Base case for the break-even table: the 3-year warranty service life (band: Delhi 2-4 years), with discount-rate
    rows recomputed for it.
"""
import io, os, re, sys, zipfile
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from common import ROOT, RES, SEED, save_json, load_json
import fade_model as fm
from lifesim import sim_lfp, sim_la, BASE, E_LFP_STD, E_LA_STD
from ext_data import load_k2, load_228
from safe_pickle import safe_load

sys.stdout.reconfigure(encoding="utf-8")
fit = load_json("fade_fit.json"); P_CAL, P_CYC = np.array(fit["p_cal"]), np.array(fit["p_cyc"])
sq = load_json("benchmark_sqrt.json"); P_SQ = (np.r_[sq["p_cal_sqrt"], 0.5], np.r_[sq["p_cyc_sqrt"], 0.5])
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
HUST_ZIP = os.path.join(ROOT, "data", "external", "mendeley_nsc7hnsg4s_HUST", "our_data.zip")
out = {}


def summ(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return dict(median=float(np.median(a)), lo95=float(np.percentile(a, 2.5)), hi95=float(np.percentile(a, 97.5)), n=int(a.size))


# ================================================================ (a) HUST
def hust_cells():
    cache = os.path.join(RES, "hust_cells.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache)
    z = zipfile.ZipFile(HUST_ZIP); rows = []
    for nm in sorted(n for n in z.namelist() if n.endswith(".pkl")):
        o = safe_load(z.read(nm)); key = list(o)[0]; dq = o[key]["dq"]; data = o[key]["data"]
        cyc = sorted(dq); q = np.array([float(dq[c]) for c in cyc]) / 1000.0          # Ah
        q0 = float(np.median(q[:5])); qe = float(np.median(q[-5:]))
        samp = cyc[1:-1:max(1, len(cyc) // 40)]
        dur, ich, idis, ach, adis = [], [], [], [], []
        for c in samp:
            df = data[c]; t = df["Time (s)"].to_numpy(float); i = df["Current (mA)"].to_numpy(float) / 1000.0
            dt = np.diff(t, append=t[-1]); dur.append(t[-1] - t[0])
            ch, ds = i > 0.01, i < -0.01
            if ch.any() and ds.any():
                ach.append(np.sum(i[ch] * dt[ch]) / 3600); adis.append(np.sum(-i[ds] * dt[ds]) / 3600)
                ich.append(ach[-1] / (dt[ch].sum() / 3600)); idis.append(adis[-1] / (dt[ds].sum() / 3600))
        del o, data
        rows.append(dict(cell=key, group=int(key.split("-")[0]), n_cycles=len(cyc), q0_Ah=q0, loss_end=1 - qe / q0,
                         fec_end=float(np.sum(q)) / q0, cycle_h=float(np.median(dur)) / 3600,
                         C_charge=float(np.median(ich)) / q0, C_dis=float(np.median(idis)) / q0,
                         dod=float(np.median(adis)) / q0))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows); df.to_csv(cache, index=False)
    return df


def n_to_loss(pc, py, L, cyc_h, dod, cm, T=30.0):
    f = lambda N: fm.q_cal(pc, N * cyc_h, T, 0.5) + fm.q_cyc(py, N * dod, T, dod, cm) - L
    return brentq(f, 1, 1e8) if f(1e8) > 0 else np.inf


hc = hust_cells()
hrows = []
for _, r in hc.iterrows():
    cm_raw = 0.5 * (r.C_charge + r.C_dis)
    rec = dict(cell=r.cell, group=int(r.group), N_meas=int(r.n_cycles), loss_end=r.loss_end, Cm=cm_raw, cycle_h=r.cycle_h)
    for tag, cm in (("clip1C", min(max(cm_raw, 0.2), 1.0)), ("extrap", cm_raw)):
        for mod, (pc, py) in (("tum", (P_CAL, P_CYC)), ("sqrt", P_SQ)):
            Np = n_to_loss(pc, py, r.loss_end, r.cycle_h, r.dod, cm)
            rec[f"N_pred_{mod}_{tag}"] = Np
            rec[f"ratio_{mod}_{tag}"] = r.n_cycles / Np          # measured / predicted cycles (<1: fade under-predicted)
    hrows.append(rec)
hd = pd.DataFrame(hrows)
out["hust"] = dict(
    source="Ma et al. 2022 EES doi:10.1039/D2EE01676A; data doi:10.17632/nsc7hnsg4s.2 (CC BY 4.0)",
    n_cells=int(len(hc)), cycles=summ(hc.n_cycles), cycles_min=int(hc.n_cycles.min()), cycles_max=int(hc.n_cycles.max()),
    loss_end_min=float(hc.loss_end.min()), loss_end_max=float(hc.loss_end.max()), loss_end=summ(hc.loss_end), q0=summ(hc.q0_Ah),
    C_charge=summ(hc.C_charge), C_dis=summ(hc.C_dis), dod=summ(hc.dod), cycle_h=summ(hc.cycle_h),
    ratio={c: summ(hd[c]) for c in hd.columns if c.startswith("ratio_")},
    by_group={int(g): dict(n=int(len(x)), cycles=summ(x.N_meas), C_dis=summ(hc[hc.group == g].C_dis),
                           ratio_tum_clip1C=summ(x.ratio_tum_clip1C), ratio_sqrt_clip1C=summ(x.ratio_sqrt_clip1C),
                           ratio_tum_extrap=summ(x.ratio_tum_extrap))
              for g, x in hd.groupby("group")})
print("HUST", out["hust"]["ratio"])

# ================================================================ (b) cell-quality distribution
k2 = load_k2(); a228 = load_228()


def last_ratio(df):
    """measured / predicted (unchanged TUM model) loss at each cell's last check-up"""
    g = df.sort_values("t_d").groupby("cell").tail(1)
    pred = fm.q_cal(P_CAL, g.t_d.to_numpy() * 24, g["T"].to_numpy(), g.SOC.to_numpy())
    return g.assign(pred=pred, ratio=g.loss.to_numpy() / pred)


k2r = last_ratio(k2); a228r = last_ratio(a228)
sv = load_json("sadil_validation.json")["ratio_meas_pred"]
bh = load_json("bharathamani_validation.json")["clipped 0.2C"]["implied_mult_cells123"]
m280 = load_json("bath280_validation.json")["multiplier_end"]
vf = load_json("vilsen_validation.json")
k2r24 = k2r[(k2r["T"] == 24) & (k2r.t_d > 365)]
GROUPS = {
    "TUM calibration cell": [1.0],
    "280 Ah prismatic (31-40 C)": [m280],
    "Sadil LiFeYPO4, 25 C": sv[:4],
    "K2 design E, 24 C": k2r24[k2r24.type.str.endswith("E")].ratio.tolist(),
    "K2 design P, 24 C": k2r24[k2r24.type.str.endswith("P")].ratio.tolist(),
    "228 Ah prismatic, 25 C": a228r[a228r["T"] == 25].ratio.tolist(),
    "E-rickshaw test cells": bh,
    "180 Ah forklift, 35-40 C": [vf["cell2"]["ratio_end"], vf["cell3"]["ratio_end"]],
}
k2r45 = k2r[(k2r["T"] == 45) & (k2r.t_d > 180)]
G45 = dict(GROUPS)
G45["Sadil LiFeYPO4, 45 C"] = sv[6:8]
G45["180 Ah forklift, 45 C"] = [vf["cell1"]["ratio_end"]]
G45["K2 design E, 45 C"] = k2r45[k2r45.type.str.endswith("E")].ratio.tolist()
G45["K2 design P, 45 C"] = k2r45[k2r45.type.str.endswith("P")].ratio.tolist()
G45["228 Ah prismatic, 45 C"] = a228r[a228r["T"] == 45].ratio.tolist()
for nm, G in (("le40C", GROUPS), ("with45C", G45)):
    out[f"quality_groups_{nm}"] = {k: dict(n=len(v), median=float(np.median(v)), min=float(np.min(v)), max=float(np.max(v)))
                                   for k, v in G.items()}
# design comparison at 24 C, 50 % SOC: the same time-matched medians as the SOC test of step 19 (Table 8)
SOC_TEST = load_json("ml_calendar.json")["soc_test"]
out["k2_design_24C_50pct_loss_pct"] = {t: SOC_TEST[f"{t} 24C"]["loss50_pp"] for t in ("LFP18650E", "LFP18650P")}
out["k2_design_24C_50pct_t_years"] = {t: SOC_TEST[f"{t} 24C"]["t_years"] for t in ("LFP18650E", "LFP18650P")}
print("groups", out["quality_groups_le40C"])


def draw(G, n, seed):
    r = np.random.default_rng(seed); keys = list(G)
    gi = r.integers(0, len(keys), n)
    return np.array([G[keys[g]][r.integers(0, len(G[keys[g]]))] for g in gi])


# same Monte Carlo inputs, seed and order as steps 11 and 15
RANGES = load_json("uncertainty.json")["ranges"]; names = list(RANGES)
lo = np.array([v[0] for v in RANGES.values()]); hi = np.array([v[1] for v in RANGES.values()])
N = 4000
rng = np.random.default_rng(SEED)
U = norm.cdf(rng.standard_normal((N, len(names))))
idx = rng.integers(0, len(boot), N)
X = lo + (hi - lo) * U
d = {k: X[:, i] for i, k in enumerate(names)}
E_day = d["wh_km"] * d["km_day"] / 1000; s = E_day / BASE["E_day"]
cm = dict(E_day=E_day, km_day=d["km_day"], dT_amb=d["dT_amb"], tariff=d["tariff"], r=d["r"])
la_kw = dict(price_la=d["price_la"], k_la=d["k_la"], T2_la=d["T2_la"], eta_la=d["eta_la"], scrap_la=d["scrap_la"])


def be_months(target_lcos, cmx=None):
    c = cm if cmx is None else cmx
    a = np.full(N, np.log(20.0)); b = np.full(N, np.log(60000.0))
    for _ in range(28):
        m = 0.5 * (a + b)
        ok = sim_la(E_LA_STD * s, n=N, N100=np.exp(m), **la_kw, **c)["lcos"] <= target_lcos
        b = np.where(ok, m, b); a = np.where(ok, a, m)
    L = sim_la(E_LA_STD * s, n=N, N100=np.exp(b), **la_kw, **c)["first_life"]
    return 12 * np.where(L >= 15, np.nan, L)


def mc_case(lfp_kw, p_cal=None, cmx=None):
    c = cm if cmx is None else cmx
    pc = boot[idx, :5] if p_cal is None else p_cal
    kw = dict(p_cal=pc, p_cyc=boot[idx, 5:], price_lfp=d["price_lfp"], charger_lfp=d["charger_lfp"], **c, **lfp_kw)
    ls = sim_lfp(E_LFP_STD * s, 0.9, 1, **kw); lu = sim_lfp(E_LFP_STD * s, 0.9, 0, **kw)
    la = sim_la(E_LA_STD * s, N100=d["N100"], **la_kw, **c)
    return dict(life_sched=summ(ls["first_life"]), life_unc=summ(lu["first_life"]),
                gain_sched=summ(ls["first_life"] / lu["first_life"] - 1),
                lcos_lfp_sched=summ(ls["lcos"]), p_lfp_cheaper=float(np.mean(ls["lcos"] < la["lcos"])),
                be_flooded_sched_months=summ(be_months(ls["lcos"], c)),
                be_flooded_unc_months=summ(be_months(lu["lcos"], c)),
                share_be_over_15y=float(np.mean(np.isnan(be_months(ls["lcos"], c))))), ls, lu


m_emp = draw(GROUPS, N, SEED + 20); m_emp45 = draw(G45, N, SEED + 21)
out["quality_mult_draws"] = dict(le40C=summ(m_emp), with45C=summ(m_emp45), uniform=summ(d["cell_mult"]))
mc = {}
for nm, m in (("uniform_1.0-2.5", d["cell_mult"]), ("data_le40C", m_emp), ("data_with45C", m_emp45), ("nominal_x1", np.ones(N))):
    mc[nm], _, _ = mc_case(dict(f_cal=m, f_cyc=m))
    print(nm, mc[nm], flush=True)
out["mc_quality"] = mc

# fix-v5 sensitivity of the data-based distribution to its groups (same samples, new draw seeds)
G_noTUM = {k: v for k, v in GROUPS.items() if k != "TUM calibration cell"}
G_cyc = {k: GROUPS[k] for k in ("Sadil LiFeYPO4, 25 C", "280 Ah prismatic (31-40 C)", "E-rickshaw test cells", "180 Ah forklift, 35-40 C")}
var = {}
for nm, G, sd in (("data_le40C_all", GROUPS, SEED + 20), ("data_no_calibration_cell", G_noTUM, SEED + 22),
                  ("data_cycling_only", G_cyc, SEED + 23)):
    m = draw(G, N, sd)
    r_, _, _ = mc_case(dict(f_cal=m, f_cyc=m))
    var[nm] = dict(groups=list(G), mult=summ(m), life_sched=r_["life_sched"], be_flooded_sched_months=r_["be_flooded_sched_months"],
                   share_be_over_15y=r_["share_be_over_15y"], p_lfp_cheaper=r_["p_lfp_cheaper"])
    print(nm, var[nm], flush=True)
out["quality_group_variants"] = var

# ================================================================ (c) charging gain under the K2 SOC-ratio range
def p_cal_for_ratio(P, R):
    P = np.atleast_2d(np.array(P, float)).copy(); s1, s2 = P[:, 2], P[:, 3]
    h = np.clip(((1 + s1) / R - 1) / s1, 1e-6, 0.999999)
    f0 = 1 + s1 * 0.5 ** s2; s2n = np.log(h) / np.log(0.5); f1 = 1 + s1 * h
    P[:, 3] = s2n; P[:, 0] = P[:, 0] + np.log(f0 / f1)
    return P


def ratio_100_25(P):
    P = np.atleast_2d(P); return (1 + P[:, 2]) / (1 + P[:, 2] * 0.25 ** P[:, 3])


socb = {}
_pairs = [SOC_TEST[k]["ratio_meas"] for k in ("LFP18650E 24C", "LFP18650E 45C", "LFP18650P 24C", "LFP18650P 45C")]
R_LO, R_HI = round(min(_pairs), 2), round(max(_pairs), 2)
R_MODEL = round(float((1 + P_CAL[2]) / (1 + P_CAL[2] * 0.5 ** P_CAL[3])), 2)
for R in (R_LO, R_MODEL, R_HI):
    pc = p_cal_for_ratio(boot[idx, :5], R)
    pn = p_cal_for_ratio(P_CAL, R)[0]
    det = {}
    for lab, f in (("nominal", 1.0), ("x1.19", m280)):
        a = sim_lfp(E_LFP_STD, 0.9, 1, p_cal=pn, f_cal=f, f_cyc=f)["first_life"][0]
        b = sim_lfp(E_LFP_STD, 0.9, 0, p_cal=pn, f_cal=f, f_cyc=f)["first_life"][0]
        det[lab] = dict(life_sched=float(a), life_unc=float(b), gain=float(a / b - 1))
    res_u, _, _ = mc_case(dict(f_cal=d["cell_mult"], f_cyc=d["cell_mult"]), p_cal=pc)
    res_e, _, _ = mc_case(dict(f_cal=m_emp, f_cyc=m_emp), p_cal=pc)
    socb[f"R{R:.2f}"] = dict(ratio_100_50=R, ratio_100_25_nominal=float(ratio_100_25(pn)[0]),
                             deterministic=det, mc_uniform_gain=res_u["gain_sched"], mc_data_gain=res_e["gain_sched"])
    print(R, socb[f"R{R:.2f}"], flush=True)
socb["paper_ratio_100_50"] = float((1 + P_CAL[2]) / (1 + P_CAL[2] * 0.5 ** P_CAL[3]))
out["soc_ratio_band"] = socb

# ================================================================ (d) service-life base case: discount-rate rows
cap = {}
for L in (2.0, 3.0, 4.0):
    cap[f"{L:g}y"] = dict(base=mc_case(dict(life_cap=L))[0]["be_flooded_sched_months"])
    for r_ in (0.25, 0.40):
        cmx = dict(cm, r=np.full(N, r_))
        cap[f"{L:g}y"][f"r{int(r_ * 100)}"] = mc_case(dict(life_cap=L), cmx=cmx)[0]["be_flooded_sched_months"]
    print(L, cap[f"{L:g}y"], flush=True)
out["service_life_cases"] = cap

# fill-in for Table belife: uncontrolled MC and deterministic break-evens (base inputs, 5.12 kWh LFP, 6.0 kWh flooded set)
NF = np.geomspace(25, 40000, 1500)


def be_det(lfp_kw, strategy, la_extra=None):
    tgt = sim_lfp(E_LFP_STD, 0.9, strategy, **lfp_kw)["lcos"][0]
    o = sim_la(np.full(NF.size, E_LA_STD), N100=NF, **(la_extra or {}))
    ok = o["lcos"] <= tgt; i = int(np.argmax(ok))
    return float(12 * o["first_life"][i]) if ok.any() and o["first_life"][i] < 15 else float("nan")


fill = {}
for L in (2.0, 3.0, 4.0):
    r0, _, _ = mc_case(dict(life_cap=L))
    fill[f"{L:g}y"] = dict(be_unc=r0["be_flooded_unc_months"], be_det_sched=be_det(dict(life_cap=L), 1), be_det_unc=be_det(dict(life_cap=L), 0))
for r_ in (0.25, 0.40):
    cmx = dict(cm, r=np.full(N, r_))
    r0, _, _ = mc_case(dict(life_cap=3.0), cmx=cmx)
    fill[f"3y_r{int(r_ * 100)}"] = dict(be_unc=r0["be_flooded_unc_months"], be_det_sched=be_det(dict(life_cap=3.0, r=r_), 1, dict(r=r_)),
                                       be_det_unc=be_det(dict(life_cap=3.0, r=r_), 0, dict(r=r_)))
m_med = float(np.median(m_emp))
fill["data_le40C"] = dict(be_unc=mc["data_le40C"]["be_flooded_unc_months"], median_multiplier=m_med,
                          be_det_sched_at_median=be_det(dict(f_cal=m_med, f_cyc=m_med), 1),
                          be_det_unc_at_median=be_det(dict(f_cal=m_med, f_cyc=m_med), 0))
print("belife fill", fill, flush=True)
out["belife_fill"] = fill

save_json(out, "quality_hust_socband.json")
hd.to_csv(os.path.join(RES, "hust_validation.csv"), index=False)
print("done")
