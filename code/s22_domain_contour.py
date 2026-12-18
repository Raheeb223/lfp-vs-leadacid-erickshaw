"""Step 22: calibration domain against the application domain, the effect of extrapolation, and a two-dimensional
break-even contour (required LFP life against LFP price and lead-acid set life).

(a) For each stress variable of the fade model (temperature, SOC, DoD, C-rate, throughput, time) the calibration domain
    of the TUM tests is compared with what the rickshaw duty asks of the model, deterministically and over the Monte
    Carlo inputs of Table 4 (same draw as step 6).
(b) Extrapolation cases: C-rate term extrapolated below its 0.2C floor; calendar (and cycle) loss continued linearly
    beyond the longest calibration test instead of decelerating as t^z (conservative); hotter packs. Effects on life,
    capacity fade, LCOS and the break-even set life, for several cell qualities.
(c) Break-even contour: for every LFP price and lead-acid set life, the LFP pack life at which the two LCOS are equal
    (base inputs), with the 95% range over the Monte Carlo inputs of the other economic and usage variables.

Outputs: results/domain_contour.json, paper/figs/fig_be_contour.{pdf,png}
"""
import os, time
import numpy as np, pandas as pd
from common import save_json, load_json, savefig, plt, C, SEED, RES
from lifesim import sim_lfp, sim_la, BASE, E_LFP_STD, E_LA_STD, H, DRIVE, week_temps, WEEKS_COST
import tum_data as td

T0 = time.time()
rng = np.random.default_rng(SEED)
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
M_FIELD = load_json("scenarios.json")["m_field"]
cal = td.load_calendar(); cyc = td.load_cycle()
T_CAL_H = float(cal.t_h.max())                              # longest calendar test (h)
in_dom = cyc[(cyc.DoD >= 0.4) & (0.5 * (cyc.C_ch + cyc.C_dis) <= 1.0)]
FEC_MAX = float(in_dom.FEC.max())                           # largest throughput of an in-domain cycle test
T_CYC_H = float(in_dom.t_h.max())
print(f"calendar tests up to {T_CAL_H:.0f} h ({T_CAL_H / 8766:.2f} y); in-domain cycle tests up to {FEC_MAX:.0f} FEC")

# ====================================================================== (a) calibration domain vs application
E = E_LFP_STD; c = BASE["c_rate_ch_lfp"]
dod0 = BASE["E_day"] / BASE["eta_dis_lfp"] / E
dT_op = 4.3 * (4.0 / E) ** 0.7
hh = np.where(H >= 18, H - 18, H + 6)
charging_S = (H >= 23) | (H < 7)
charging_U = (H >= 18) & (hh < dod0 / c)
Tb_all, Top = [], []
for w in range(52):
    Ta = week_temps(w, np.zeros(1))[0]
    Tb_all.append(Ta + dT_op * (DRIVE | charging_S))
    Top.append((Ta + dT_op)[DRIVE].mean())
Tb_all = np.concatenate(Tb_all); Top = np.array(Top)
Cm = 0.5 * (c + BASE["E_day"] / 8 / E)
o_nom = sim_lfp(E, 0.9, 1); o_svy = sim_lfp(E, 0.9, 1, f_cal=M_FIELD, f_cyc=M_FIELD)
L_nom, L_svy = float(o_nom["first_life"][0]), float(o_svy["first_life"][0])
fec_day = dod0
dom = [
    dict(variable="Temperature, calendar term (battery, hourly)", calibration="0-60 C (17 test points)",
         application=f"{Tb_all.min():.1f}-{Tb_all.max():.1f} C", share_outside=float(((Tb_all < 0) | (Tb_all > 60)).mean()), status="inside"),
    dict(variable="Temperature, cycle term (mean over driving hours)", calibration="25-40 C",
         application=f"{Top.min():.1f}-{Top.max():.1f} C (weekly)", share_outside=float(((Top < 25) | (Top > 40)).mean()),
         status="partly below 25 C (winter)"),
    dict(variable="SOC at rest and in use", calibration="0-100%", application="10-100%", share_outside=0.0, status="inside"),
    dict(variable="Depth of discharge (daily)", calibration=">= 40% (40-100%)", application=f"{dod0 * 100:.0f}% new, rising to {dod0 / 0.8 * 100:.0f}% at 80% SOH",
         share_outside=0.0, status="inside"),
    dict(variable="Mean C-rate, cycle term", calibration="0.2-1C (clipped below)", application=f"{Cm:.3f}C (charge 0.2C, discharge {BASE['E_day'] / 8 / E:.3f}C)",
         share_outside=1.0, status="below the floor; clipped to 0.2C (extrapolation tested)"),
    dict(variable="Peak C-rate", calibration="up to 2C (2C test out of domain)", application="0.52C (synthetic), 0.30C (measured log)", share_outside=0.0, status="inside"),
    dict(variable="Throughput (FEC) to end of life", calibration=f"up to {FEC_MAX:,.0f} FEC", application=f"{fec_day * 365 * L_nom:,.0f} (nominal), {fec_day * 365 * L_svy:,.0f} (survey-anchored)",
         share_outside=0.0, status="inside"),
    dict(variable="Elapsed time", calibration=f"up to {T_CAL_H / 8766:.2f} years (calendar and cycle tests)",
         application=f"{L_nom:.1f} y (nominal), {L_svy:.1f} y (survey-anchored)",
         share_outside=float(max(0.0, 1 - T_CAL_H / 8766 / L_nom)), status="beyond the tests for most of the life"),
]
dom = pd.DataFrame(dom)
print(dom.to_string(index=False))

# Monte Carlo inputs of Table 4 (same draw as step 6)
RANGES = dict(price_lfp=(16000, 23000), price_la=(7500, 10000), tariff=(9.6, 14.0), r=(0.06, 0.18),
              wh_km=(30, 50), km_day=(80, 130), dT_amb=(-1.0, 2.0), cell_mult=(1.0, 2.5),
              N100=(210, 1020), k_la=(0.8, 1.3), T2_la=(12, 34), eta_la=(0.70, 0.85), scrap_la=(0.0, 4160.0), charger_lfp=(5000, 10000))
N = 4000
lo = np.array([v[0] for v in RANGES.values()]); hi = np.array([v[1] for v in RANGES.values()])
X = lo + (hi - lo) * rng.random((N, len(RANGES)))
idx = rng.integers(0, len(boot), N)
d = {k: X[:, i] for i, k in enumerate(RANGES)}
E_day = d["wh_km"] * d["km_day"] / 1000; scale = E_day / BASE["E_day"]
common = dict(E_day=E_day, km_day=d["km_day"], dT_amb=d["dT_amb"], tariff=d["tariff"], r=d["r"])


def mc_lfp(**extra):
    return sim_lfp(E_LFP_STD * scale, 0.9, 1, p_cal=boot[idx, :5], p_cyc=boot[idx, 5:], f_cal=d["cell_mult"], f_cyc=d["cell_mult"],
                   price_lfp=d["price_lfp"], charger_lfp=d["charger_lfp"], **common, **{k: np.full(N, v) for k, v in extra.items()})


la_mc = sim_la(E_LA_STD * scale, price_la=d["price_la"], N100=d["N100"], k_la=d["k_la"], T2_la=d["T2_la"],
               eta_la=d["eta_la"], scrap_la=d["scrap_la"], **common)
mc_base = mc_lfp()
mc_lin = mc_lfp(x0_cal=T_CAL_H, x0_cyc=FEC_MAX)
mc_crate = mc_lfp(c_clip=0.0)
Tmax_mc = 29.2 + 4 + dT_op + d["dT_amb"]                # hottest month mean + diurnal amplitude + operating rise
mc_dom = dict(share_life_beyond_tests=float((mc_base["first_life"] > T_CAL_H / 8766).mean()),
              share_T_above_40=float((Tmax_mc > 40).mean()), share_crate_below_floor=1.0,
              median_life_base=float(np.median(mc_base["first_life"])), median_life_lin=float(np.median(mc_lin["first_life"])),
              median_life_crate=float(np.median(mc_crate["first_life"])),
              p_lfp_cheaper_base=float((mc_base["lcos"] < la_mc["lcos"]).mean()), p_lfp_cheaper_lin=float((mc_lin["lcos"] < la_mc["lcos"]).mean()),
              p_lfp_cheaper_crate=float((mc_crate["lcos"] < la_mc["lcos"]).mean()),
              life_base=[float(np.percentile(mc_base["first_life"], q)) for q in (2.5, 50, 97.5)],
              life_lin=[float(np.percentile(mc_lin["first_life"], q)) for q in (2.5, 50, 97.5)])
print("MC domain:", {k: (np.round(v, 3) if not isinstance(v, list) else np.round(v, 2)) for k, v in mc_dom.items()})

# ====================================================================== (b) extrapolation cases (deterministic)
NF = np.geomspace(25, 40000, 1500)
la_grid = sim_la(np.full(NF.size, E_LA_STD), N100=NF)


def be_months(lcos_t, la=la_grid):
    ok = la["lcos"] <= lcos_t; i = int(np.argmax(ok))
    return float(12 * la["first_life"][i]) if ok.any() and la["first_life"][i] < 15 else float("nan")


QUAL = {"nominal": 1.0, "280 Ah (x1.19)": 1.19, "survey-anchored (x1.76)": M_FIELD, "e-rickshaw (x2.75)": 2.75}
CASES = {"base (as published)": {},
         "C-rate term extrapolated below 0.2C": dict(c_clip=0.0),
         "linear beyond the longest tests (calendar and cycle)": dict(x0_cal=T_CAL_H, x0_cyc=FEC_MAX),
         "linear beyond tests + C-rate extrapolated": dict(x0_cal=T_CAL_H, x0_cyc=FEC_MAX, c_clip=0.0),
         "linear beyond tests + C-rate extrapolated + ambient +2 K": dict(x0_cal=T_CAL_H, x0_cyc=FEC_MAX, c_clip=0.0, dT_amb=2.0)}
yrs_idx = {"2.42y": int(round(T_CAL_H / 8766 * 52)) - 1, "5y": 5 * 52 - 1, "10y": 10 * 52 - 1}
ext = []
for qn, f in QUAL.items():
    for cn, kw in CASES.items():
        o = sim_lfp(E_LFP_STD, 0.9, 1, record=True, f_cal=f, f_cyc=f, **kw)
        ou = sim_lfp(E_LFP_STD, 0.9, 0, f_cal=f, f_cyc=f, **kw)
        la_kw = {k: v for k, v in kw.items() if k == "dT_amb"}
        la_g = sim_la(np.full(NF.size, E_LA_STD), N100=NF, **la_kw) if la_kw else la_grid
        # capacity loss of the first pack on a pack that is not replaced (life_cap inf, nominal trajectory until EOL)
        o_nr = sim_lfp(E_LFP_STD, 0.9, 1, record=True, f_cal=f, f_cyc=f, **kw)
        tr = o_nr["traj"][:, 0]
        first = int(o_nr["first_life"][0] * 52)
        fade = {k: (float(1 - tr[i]) if i < first else float("nan")) for k, i in yrs_idx.items()}
        ext.append(dict(quality=qn, case=cn, life_S=float(o["first_life"][0]), life_U=float(ou["first_life"][0]),
                        gain=float(o["first_life"][0] / ou["first_life"][0] - 1), lcos_S=float(o["lcos"][0]),
                        be_months=be_months(o["lcos"][0], la_g), **{f"fade_{k}": v for k, v in fade.items()}))
ext = pd.DataFrame(ext)
print(ext.round(3).to_string(index=False))

# ====================================================================== (c) break-even contour
# LCOS of an LFP pack replaced every L years (nominal fade, life_cap = L) is linear in the LFP price, so two prices
# give it exactly at every price. Lead-acid: LCOS against set life from an N100 grid.
NS = 300
Xs = X[:NS]; ds = {k: Xs[:, i] for i, k in enumerate(RANGES)}
Es = ds["wh_km"] * ds["km_day"] / 1000; scs = Es / BASE["E_day"]
L_GRID = np.r_[np.arange(0.5, 6.01, 0.25), np.arange(6.5, 10.01, 0.5)]
PR = np.array([12000.0, 40000.0])
P_GRID = np.arange(12000, 40001, 1000.0)
LA_LIFE = np.arange(6, 36.1, 1.0)                           # months


def lfp_lcos(samples):
    """returns lcos[sample, L, price] for the two anchor prices (samples=None: base inputs)"""
    if samples is None:
        n_s = 1; kw = {}
        sc = np.ones(1)
    else:
        n_s = NS; sc = scs
        kw = dict(E_day=Es, km_day=ds["km_day"], dT_amb=ds["dT_amb"], tariff=ds["tariff"], r=ds["r"], charger_lfp=ds["charger_lfp"])
    out = np.zeros((n_s, len(L_GRID), 2))
    for j, p in enumerate(PR):
        rep = lambda a: np.repeat(np.asarray(a, float)[None, :], len(L_GRID), 0).ravel()
        kk = {k: rep(v) for k, v in kw.items()}
        Lc = np.repeat(L_GRID[:, None], n_s, 1).ravel()
        o = sim_lfp(E_LFP_STD * rep(sc), 0.9, 1, life_cap=Lc, price_lfp=np.full(Lc.size, p), **kk)
        out[:, :, j] = o["lcos"].reshape(len(L_GRID), n_s).T
    return out


def la_lcos_at_life(samples):
    """returns lcos[sample, LA_LIFE] (interpolated on an N100 grid)"""
    NG = np.geomspace(40, 6000, 160)
    if samples is None:
        o = sim_la(np.full(NG.size, E_LA_STD), N100=NG)
        lf, lc = 12 * o["first_life"][None, :], o["lcos"][None, :]
    else:
        rep = lambda a: np.repeat(np.asarray(a, float)[:, None], NG.size, 1).ravel()
        o = sim_la(E_LA_STD * rep(scs), N100=np.tile(NG, NS), price_la=rep(ds["price_la"]), k_la=rep(ds["k_la"]), T2_la=rep(ds["T2_la"]),
                   eta_la=rep(ds["eta_la"]), scrap_la=rep(ds["scrap_la"]), E_day=rep(Es), km_day=rep(ds["km_day"]), dT_amb=rep(ds["dT_amb"]),
                   tariff=rep(ds["tariff"]), r=rep(ds["r"]))
        lf, lc = 12 * o["first_life"].reshape(NS, NG.size), o["lcos"].reshape(NS, NG.size)
    out = np.zeros((lf.shape[0], LA_LIFE.size))
    for i in range(lf.shape[0]):
        srt = np.argsort(lf[i]); out[i] = np.interp(LA_LIFE, lf[i][srt], lc[i][srt])
    return out


def required_life(lfp, la):
    """required LFP life [sample, price, la_life]"""
    ns = lfp.shape[0]; req = np.full((ns, P_GRID.size, LA_LIFE.size), np.nan)
    for s_ in range(ns):
        a = (lfp[s_, :, 1] - lfp[s_, :, 0]) / (PR[1] - PR[0])
        for ip, p in enumerate(P_GRID):
            lc = lfp[s_, :, 0] + a * (p - PR[0])               # LCOS against L (decreasing)
            for il, tgt in enumerate(la[s_]):
                if lc[-1] > tgt:
                    req[s_, ip, il] = np.inf                    # even a 10-year pack is dearer
                elif lc[0] <= tgt:
                    req[s_, ip, il] = L_GRID[0]
                else:
                    k = int(np.argmax(lc <= tgt))
                    req[s_, ip, il] = np.interp(tgt, [lc[k], lc[k - 1]], [L_GRID[k], L_GRID[k - 1]])
    return req


req_base = required_life(lfp_lcos(None), la_lcos_at_life(None))[0]
req_mc = required_life(lfp_lcos(True), la_lcos_at_life(True))
fin = np.where(np.isfinite(req_mc), req_mc, 99.0)
req_med = np.median(fin, 0); req_lo = np.percentile(fin, 2.5, 0); req_hi = np.percentile(fin, 97.5, 0)
ip20 = int(np.argmin(np.abs(P_GRID - 20000)))
chk = {f"{int(m)}mo": dict(base=float(req_base[ip20, int(m - 6)]), mc_med=float(req_med[ip20, int(m - 6)]),
                           mc_lo=float(req_lo[ip20, int(m - 6)]), mc_hi=float(req_hi[ip20, int(m - 6)])) for m in (8, 12, 18, 24)}
print("required LFP life at Tk 20,000/kWh:", chk)

fig, ax = plt.subplots(figsize=(4.6, 3.4))
Z = np.where(np.isfinite(req_base), req_base, 12).T
lev = [1, 1.5, 2, 3, 4, 5, 6, 8, 10]
cf = ax.contourf(P_GRID / 1000, LA_LIFE, np.clip(Z, 0.5, 10.5), levels=[0.5] + lev + [10.5], cmap="YlGnBu", alpha=0.85)
cs = ax.contour(P_GRID / 1000, LA_LIFE, Z, levels=lev, colors="k", linewidths=0.6)
ax.clabel(cs, fmt=lambda v: f"{v:g} y", fontsize=6)
for Zb, ls in ((req_lo, "--"), (req_hi, "--")):
    ax.contour(P_GRID / 1000, LA_LIFE, np.clip(Zb, 0, 12).T, levels=[3], colors=[C["red"]], linewidths=0.9, linestyles=ls)
ax.contour(P_GRID / 1000, LA_LIFE, np.clip(req_med, 0, 12).T, levels=[3], colors=[C["red"]], linewidths=1.2)
ax.axvspan(16, 23, color="0.5", alpha=0.12, lw=0); ax.axhspan(12, 18, color=C["orange"], alpha=0.12, lw=0)
ax.set_xlabel("LFP pack price (thousand Tk kWh$^{-1}$)"); ax.set_ylabel("Flooded-set life (months)")
ax.set_title("Required LFP pack life (years); base inputs", fontsize=8)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color=C["red"], lw=1.2, label="3-year pack, MC median"),
                   Line2D([], [], color=C["red"], lw=0.9, ls="--", label="3-year pack, MC 95% range")],
          loc="upper right", fontsize=6, frameon=True, framealpha=0.85)
ax.text(16.2, 6.6, "listed prices", fontsize=6, color="0.3"); ax.text(30.5, 12.6, "reported lives", fontsize=6, color=C["orange"])
fig.tight_layout(); savefig(fig, "fig_be_contour")

save_json(dict(calibration=dict(T_cal_h=T_CAL_H, fec_max=FEC_MAX, t_cyc_h=T_CYC_H), domain=dom.to_dict("records"),
               domain_mc=mc_dom, extrapolation=ext.to_dict("records"),
               contour=dict(P_grid=P_GRID.tolist(), la_life_months=LA_LIFE.tolist(), L_grid=L_GRID.tolist(), n_samples=NS,
                            base=np.where(np.isfinite(req_base), req_base, -1).tolist(), mc_median=req_med.tolist(),
                            mc_lo=req_lo.tolist(), mc_hi=req_hi.tolist(), check_20000=chk),
               runtime_s=time.time() - T0), "domain_contour.json")
print(f"done in {time.time() - T0:.0f} s")
