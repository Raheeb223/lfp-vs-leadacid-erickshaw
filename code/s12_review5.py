"""Step 12 (revision 5): analyses requested in the fifth review.

(a) Break-even map. LFP pack life is set directly (nominal fade, pack replaced every L years for whatever reason), so the
    lead-acid set life at which the two LCOS are equal can be read for any LFP life, without choosing a fade multiplier
    or a lead-acid cycle life. Monte Carlo over all economic and usage inputs.
(b) The e-rickshaw cycling study (Bharathamani et al. 2025): cells reached 80 % after 740-793 equivalent full cycles
    (their "Ah turnover", Eq. 1, is already normalised by capacity) at 25 degC. Two readings: (i) that FEC count as the
    pack life at the base daily throughput; (ii) the loss multiplier implied by the test (s02e) applied to the field
    model, which adds Dhaka temperatures and overnight rest.
(c) Charging: gains against a slower (0.1C) on-arrival baseline, and scheduled charging with a minimum rest SOC.
(d) Calibration domain and heat: C-rate extrapolated below the 0.2C clip; daytime solar heating of the enclosure.
(e) Demand uncertainty: LFP pack size chosen for minimum worst-case regret across daily demands.
(f) Operating intensity: 300 operating days per year and 6 h shifts.
(g) Economics: LFP price, break-even LFP-only extra cost (BMS, theft, charger replacement), relabelled cells with less
    real capacity than labelled, and the driver's cash outlay with and without financing.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from common import save_json, load_json, RES, SEED, savefig, plt, C
from lifesim import sim_lfp, sim_la, n100_for_life, BASE, E_LFP_STD, E_LA_STD, disc, WEEKS_COST

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
RANGES = load_json("uncertainty.json")["ranges"]; names = list(RANGES)
lo = np.array([v[0] for v in RANGES.values()]); hi = np.array([v[1] for v in RANGES.values()])
F_SURVEY = 1.76
out = {}


def summ(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return dict(median=float(np.median(a)), lo95=float(np.percentile(a, 2.5)), hi95=float(np.percentile(a, 97.5)),
                q25=float(np.percentile(a, 25)), q75=float(np.percentile(a, 75)))


# ------------------------------------------------------------------ Monte Carlo samples (same design and seed as s11)
N = 4000
rng = np.random.default_rng(SEED)
U = norm.cdf(rng.standard_normal((N, len(names))))
idx = rng.integers(0, len(boot), N)
X = lo + (hi - lo) * U
d = {k: X[:, i] for i, k in enumerate(names)}
E_day = d["wh_km"] * d["km_day"] / 1000; s = E_day / BASE["E_day"]
CM = dict(E_day=E_day, km_day=d["km_day"], dT_amb=d["dT_amb"], tariff=d["tariff"], r=d["r"])
LA_KW = dict(price_la=d["price_la"], k_la=d["k_la"], T2_la=d["T2_la"], eta_la=d["eta_la"], scrap_la=d["scrap_la"])


def be_mc(lfp_kw, strategy=1):
    """Monte Carlo break-even lead-acid set life (years) for a given LFP configuration."""
    lfp = sim_lfp(E_LFP_STD * s, 0.9, strategy, p_cal=boot[idx, :5], p_cyc=boot[idx, 5:], price_lfp=d["price_lfp"],
                  charger_lfp=d["charger_lfp"], **CM, **lfp_kw)
    a = np.full(N, np.log(20.0)); b = np.full(N, np.log(60000.0))
    for _ in range(28):
        m = 0.5 * (a + b)
        ok = sim_la(E_LA_STD * s, n=N, N100=np.exp(m), **LA_KW, **CM)["lcos"] <= lfp["lcos"]
        b = np.where(ok, m, b); a = np.where(ok, a, m)
    life = sim_la(E_LA_STD * s, n=N, N100=np.exp(b), **LA_KW, **CM)["first_life"]
    return np.where(life >= 15, np.nan, life), lfp


NF = np.geomspace(25, 40000, 1500)


def be_det(lfp_kw=None, la_kw=None, strategy=1, E_lfp=E_LFP_STD, E_la=E_LA_STD):
    """Deterministic break-even lead-acid set life (months) at base inputs (or overrides)."""
    lfp_kw = lfp_kw or {}; la_kw = la_kw or {}
    tgt = sim_lfp(E_lfp, 0.9, strategy, **lfp_kw)["lcos"][0]
    o = sim_la(np.full(NF.size, E_la), N100=NF, **la_kw)
    ok = o["lcos"] <= tgt
    return float(12 * o["first_life"][int(np.argmax(ok))]) if ok.any() and o["first_life"][int(np.argmax(ok))] < 15 else float("nan")


# ------------------------------------------------------------------ (a) break-even map: LFP pack life -> lead-acid set life
fec_day = BASE["E_day"] / 0.985 / E_LFP_STD
BHV = load_json("bharathamani_validation.json")
FEC_BH = [r["FEC_meas"] for r in BHV["rows"] if r["case"] == "clipped 0.2C"]   # 785, 780, 793, 739 FEC to end of life
L_bh = 780 / fec_day / 365                                     # 780 FEC, the end-of-life turnover stated in the paper
M_BH = BHV["clipped 0.2C"]["implied_mult_cells123"]            # loss multipliers implied for cells 1-3 (about 2.7-2.8)
L_grid = sorted([0.5, 0.75, 1.0, 1.5, 2.0, L_bh, 4.0, 5.0, 6.0, 8.0, 10.0])
bmap = []
for L in L_grid:
    life, lfp = be_mc(dict(life_cap=L))
    row = dict(lfp_life_y=L, be_mc_mo=summ(12 * life), unresolved=float(np.mean(~np.isfinite(life))),
               be_det_mo=be_det(dict(life_cap=L)))
    bmap.append(row)
    print(f"LFP life {L:5.2f} y -> LA break-even {row['be_mc_mo']['median']:6.1f} mo "
          f"[{row['be_mc_mo']['lo95']:.1f}, {row['be_mc_mo']['hi95']:.1f}]  det {row['be_det_mo']:.1f}  unres {row['unresolved']:.3f}")
out["breakeven_map"] = bmap
# inverse reading: the LFP pack life needed to beat a lead-acid set of a given life (interpolated on the median curve)
Lg = np.array([r["lfp_life_y"] for r in bmap]); Bm = np.array([r["be_mc_mo"]["median"] for r in bmap])
Bd = np.array([r["be_det_mo"] for r in bmap])
inv = {}
for la_mo in (8, 12, 18, 24):
    inv[str(la_mo)] = dict(lfp_life_needed_y_mc_median=float(np.interp(la_mo, Bm, Lg)),
                           lfp_life_needed_y_det=float(np.interp(la_mo, Bd, Lg)))
print("LFP pack life needed to match a lead-acid set life:", inv)
out["lfp_life_needed"] = inv

# ------------------------------------------------------------------ (b) Bharathamani reading
bh = []
for fec in (min(FEC_BH), 780, max(FEC_BH)):
    L = fec / fec_day / 365
    bh.append(dict(fec=fec, lfp_life_mo=12 * L, be_det_mo=be_det(dict(life_cap=L)), be_det_uncontrolled_mo=be_det(dict(life_cap=L), strategy=0)))
life_bh, _ = be_mc(dict(life_cap=L_bh))
bh_mult = []
for m in (min(M_BH), float(np.mean(M_BH)), max(M_BH)):
    o_s = sim_lfp(E_LFP_STD, 0.9, 1, f_cal=m, f_cyc=m); o_u = sim_lfp(E_LFP_STD, 0.9, 0, f_cal=m, f_cyc=m)
    bh_mult.append(dict(mult=m, life_S_y=float(o_s["first_life"][0]), life_U_y=float(o_u["first_life"][0]),
                        be_det_mo=be_det(dict(f_cal=m, f_cyc=m)), be_det_uncontrolled_mo=be_det(dict(f_cal=m, f_cyc=m), strategy=0)))
m_bh = float(np.mean(M_BH))
life_bhm, lfp_bhm = be_mc(dict(f_cal=m_bh, f_cyc=m_bh))
life_bhu, lfp_bhu = be_mc(dict(f_cal=m_bh, f_cyc=m_bh), strategy=0)
# deterministic range as in Table 8: 6.0 and 5.4 kWh lead-acid sets, lead-acid efficiency 0.78 and 0.876
det_rng = [be_det(dict(f_cal=m_bh, f_cyc=m_bh), dict(eta_la=eta), E_la=E) for E in (6.0, 5.4) for eta in (0.78, 0.876)]
out["bharathamani"] = dict(fec_per_day=fec_day, fec_eol=FEC_BH, cases=bh, mc_780=summ(12 * life_bh),
                           mult_cases=bh_mult, mc_mult=summ(12 * life_bhm), mc_mult_lfp_life_y=summ(lfp_bhm["first_life"]),
                           mc_mult_uncontrolled=summ(12 * life_bhu), det_range_mo=[min(det_rng), max(det_rng)],
                           life_det_S_y=float(sim_lfp(E_LFP_STD, 0.9, 1, f_cal=m_bh, f_cyc=m_bh)["first_life"][0]))
print("Bharathamani:", out["bharathamani"])

# ------------------------------------------------------------------ (c) charging baselines and rest-SOC floor
mult = d["cell_mult"]
common_lfp = dict(p_cal=boot[idx, :5], p_cyc=boot[idx, 5:], f_cal=mult, f_cyc=mult, price_lfp=d["price_lfp"], charger_lfp=d["charger_lfp"], **CM)
strat_defs = {
    "U, 0.2C on arrival (base)": (0, {}),
    "U, 0.1C on arrival": (0, dict(c_rate_ch_lfp=0.1)),
    "S, scheduled 23:00-07:00": (1, {}),
    "S with 20% rest floor": (3, dict(soc_mid=0.2)),
    "S with 30% rest floor": (3, dict(soc_mid=0.3)),
    "T, two-stage to 50%": (2, {}),
}
mc_s = {k: sim_lfp(E_LFP_STD * s, 0.9, st, **common_lfp, **kw) for k, (st, kw) in strat_defs.items()}
sched = []
for base_k in ("U, 0.2C on arrival (base)", "U, 0.1C on arrival"):
    b0 = mc_s[base_k]
    for k in strat_defs:
        if k.startswith("U"):
            continue
        o = mc_s[k]
        sched.append(dict(baseline=base_k, strategy=k, life_gain_pct=summ(100 * (o["first_life"] / b0["first_life"] - 1)),
                          lcos_red_pct=summ(100 * (1 - o["lcos"] / b0["lcos"])), share_better=float(np.mean(o["lcos"] < b0["lcos"]))))
det_s = []
for f in (1.0, F_SURVEY):
    for k, (st, kw) in strat_defs.items():
        o = sim_lfp(E_LFP_STD, 0.9, st, f_cal=f, f_cyc=f, **kw)
        det_s.append(dict(mult=f, strategy=k, life_y=float(o["first_life"][0]), lcos=float(o["lcos"][0])))
for r_ in sched:
    print(r_["baseline"], "->", r_["strategy"], "life", round(r_["life_gain_pct"]["median"], 1), "LCOS", round(r_["lcos_red_pct"]["median"], 1), r_["share_better"])
print(pd.DataFrame(det_s).round(2).to_string(index=False))
# reserve arithmetic: standby current that would empty the 10 % reserve of a 100 Ah pack between 18:00 and 23:00
reserve_Ah = 0.10 * 100
out["scheduling"] = dict(mc=sched, det=det_s, standby_current_to_empty_reserve_5h_A=reserve_Ah / 5,
                         days_to_empty_reserve_at_30mA=reserve_Ah / 0.030 / 24)

# ------------------------------------------------------------------ (d) calibration domain and solar heating
dom = []
for lab, kw in (("base", {}), ("C-rate unclipped (b2 extrapolated)", dict(c_clip=0.0)),
                ("solar +10 K peak", dict(dT_solar=10.0)), ("solar +15 K peak", dict(dT_solar=15.0)),
                ("solar +15 K and dT_amb +2 K", dict(dT_solar=15.0, dT_amb=2.0))):
    la_kw = {k: v for k, v in kw.items() if k in ("dT_solar", "dT_amb")}
    row = dict(case=lab)
    for f, tag in ((1.0, "nom"), (F_SURVEY, "svy")):
        u = sim_lfp(E_LFP_STD, 0.9, 0, f_cal=f, f_cyc=f, **kw); sc = sim_lfp(E_LFP_STD, 0.9, 1, f_cal=f, f_cyc=f, **kw)
        row[f"life_U_{tag}"] = float(u["first_life"][0]); row[f"life_S_{tag}"] = float(sc["first_life"][0])
        row[f"gain_{tag}_pct"] = float(100 * (sc["first_life"][0] / u["first_life"][0] - 1))
        row[f"be_{tag}_mo"] = be_det(dict(f_cal=f, f_cyc=f, **kw), la_kw)
    row["la_life_mo"] = float(12 * sim_la(E_LA_STD, **la_kw)["first_life"][0])
    dom.append(row)
print(pd.DataFrame(dom).round(2).to_string(index=False))
out["domain_solar"] = dom

# ------------------------------------------------------------------ (e) demand uncertainty: minimax-regret pack size
Es = np.array([5.0, 5.12, 5.5, 6.0, 6.5, 7.0]); Ds = np.array([3.0, 3.54, 4.04, 4.4])
size = []
for f in (1.0, F_SURVEY):
    M = np.full((Es.size, Ds.size), np.nan)
    for j, Dd in enumerate(Ds):
        o = sim_lfp(Es, 0.9, 1, f_cal=f, f_cyc=f, E_day=Dd, km_day=Dd / 0.034)
        M[:, j] = o["lcos"]
    best = np.nanmin(M, axis=0)
    regret = np.where(np.isnan(M), np.inf, M / best[None, :] - 1)
    worst = regret.max(1)
    k = int(np.argmin(worst))
    size.append(dict(mult=f, sizes=Es.tolist(), demands=Ds.tolist(), lcos=np.round(M, 2).tolist(),
                     max_regret_pct=(100 * worst).round(2).tolist(), minimax_size=float(Es[k]), minimax_regret_pct=float(100 * worst[k])))
    print("mult", f, "max regret by size", dict(zip(Es, (100 * worst).round(1))), "-> minimax", Es[k])
out["sizing_regret"] = size
# the minimax-regret pack (6.0 kWh) at base demand: life, LCOS, break-even life, and relabelled cells
E6 = 6.0
p6 = []
for f, tag in ((1.0, "nominal"), (1.19, "280 Ah"), (1.61, "Sadil"), (F_SURVEY, "survey-anchored"), (2.5, "poor")):
    o5 = sim_lfp(5.0, 0.9, 1, f_cal=f, f_cyc=f); o6 = sim_lfp(E6, 0.9, 1, f_cal=f, f_cyc=f)
    row = dict(mult=f, lfp=tag, life_5=float(o5["first_life"][0]), lcos_5=float(o5["lcos"][0]),
               life_6=float(o6["first_life"][0]), lcos_6=float(o6["lcos"][0]), penalty_pct=float(100 * (o6["lcos"][0] / o5["lcos"][0] - 1)),
               be_6_mo=be_det(dict(f_cal=f, f_cyc=f), E_lfp=E6), be_5_mo=be_det(dict(f_cal=f, f_cyc=f), E_lfp=5.0))
    for ct in (0.9, 0.8):
        oc = sim_lfp(E6, 0.9, 1, f_cal=f, f_cyc=f, cap_true=ct)
        row[f"life_6_cap{int(ct*100)}"] = float(oc["first_life"][0]); row[f"be_6_cap{int(ct*100)}_mo"] = be_det(dict(f_cal=f, f_cyc=f, cap_true=ct), E_lfp=E6)
    p6.append(row)
print(pd.DataFrame(p6).round(2).to_string(index=False))
out["pack_6kwh"] = p6

# ------------------------------------------------------------------ (f) operating intensity
op = []
for lab, kw in (("365 d, 8 h (base)", {}), ("300 d, 8 h", dict(days=300 / 365 * 7)),
                ("365 d, 6 h", dict(E_day=BASE["E_day"] * 0.75, km_day=BASE["km_day"] * 0.75)),
                ("300 d, 6 h", dict(days=300 / 365 * 7, E_day=BASE["E_day"] * 0.75, km_day=BASE["km_day"] * 0.75))):
    row = dict(case=lab, la_life_mo=float(12 * sim_la(E_LA_STD, **kw)["first_life"][0]))
    for f, tag in ((1.0, "nom"), (F_SURVEY, "svy")):
        o = sim_lfp(E_LFP_STD, 0.9, 1, f_cal=f, f_cyc=f, **kw)
        row[f"lfp_life_{tag}"] = float(o["first_life"][0]); row[f"be_{tag}_mo"] = be_det(dict(f_cal=f, f_cyc=f, **kw), kw)
    op.append(row)
print(pd.DataFrame(op).round(2).to_string(index=False))
out["operating_intensity"] = op

# ------------------------------------------------------------------ (g) economics
pr = []
for p in (12000, 16000, 20000, 23000, 32000, 40000):
    row = dict(price_lfp=p)
    for f, tag in ((1.0, "nom"), (1.19, "bath"), (F_SURVEY, "svy")):
        row[f"be_{tag}_mo"] = be_det(dict(f_cal=f, f_cyc=f, price_lfp=p))
    pr.append(row)
print(pd.DataFrame(pr).round(1).to_string(index=False))
out["lfp_price"] = pr

# break-even LFP-only extra cost (Tk per year, level) against lead-acid sets of reported life
annuity = sum(disc(w, BASE["r"]) for w in range(WEEKS_COST)) / 52
extra = []
for la_mo in (8, 12, 18, 24):
    n100 = n100_for_life(la_mo / 12, E_LA_STD)
    la = sim_la(E_LA_STD, N100=n100)
    for f, tag in ((1.0, "nominal"), (F_SURVEY, "survey-anchored")):
        o = sim_lfp(E_LFP_STD, 0.9, 1, f_cal=f, f_cyc=f)
        allow = (la["lcos"][0] - o["lcos"][0]) * o["energy_pv"][0] / annuity
        extra.append(dict(la_life_mo=la_mo, lfp=tag, lcos_la=float(la["lcos"][0]), lcos_lfp=float(o["lcos"][0]), extra_tk_per_year=float(allow)))
print(pd.DataFrame(extra).round(1).to_string(index=False))
out["extra_cost_breakeven"] = extra

# relabelled cells: real capacity below the label (priced at the label)
rel = []
for ct in (1.0, 0.9, 0.8):
    row = dict(cap_true=ct)
    for f, tag in ((1.0, "nom"), (F_SURVEY, "svy")):
        o = sim_lfp(E_LFP_STD, 0.9, 1, f_cal=f, f_cyc=f, cap_true=ct)
        row[f"life_{tag}"] = float(o["first_life"][0]); row[f"lcos_{tag}"] = float(o["lcos"][0])
        row[f"be_{tag}_mo"] = be_det(dict(f_cal=f, f_cyc=f, cap_true=ct))
    rel.append(row)
print(pd.DataFrame(rel).round(2).to_string(index=False))
out["relabelled"] = rel

# driver's cash outlay (undiscounted, monthly), lead-acid bought for cash; LFP for cash or on a 24-month loan
months = np.arange(0, 121)
e_grid_la = BASE["E_day"] / (BASE["eta_la"] * BASE["eta_charger"]) * 365 / 12 * BASE["tariff"]
e_grid_lfp = BASE["E_day"] / (0.975 * BASE["eta_charger"]) * 365 / 12 * BASE["tariff"]
la_cost = E_LA_STD * BASE["price_la"]; lfp_cost = E_LFP_STD * BASE["price_lfp"] + BASE["charger_lfp"]


def la_outlay(life_mo):
    c = np.zeros(months.size); c[0] += la_cost
    t = life_mo
    while t < months[-1]:          # a purchase at month 120 would serve year 11, outside the horizon
        c[int(np.ceil(t))] += (la_cost - BASE["scrap_la"] * E_LA_STD); t += life_mo
    c[1:] += e_grid_la
    return np.cumsum(c)


def lfp_outlay(life_y, rate=None, n_loan=24):
    c = np.zeros(months.size)
    pack = E_LFP_STD * BASE["price_lfp"]
    if rate is None:
        c[0] += lfp_cost
    else:
        i = rate / 12; pay = lfp_cost * i / (1 - (1 + i) ** -n_loan)
        c[1:n_loan + 1] += pay
    t = 12 * life_y
    while t < months[-1]:          # a purchase at month 120 would serve year 11, outside the horizon
        c[int(np.ceil(t))] += pack; t += 12 * life_y
    c[1:] += e_grid_lfp
    return np.cumsum(c)


def crossover(a, b):
    k = np.where(b <= a)[0]; k = k[k > 0]
    return int(k[0]) if len(k) else None


life_svy = float(sim_lfp(E_LFP_STD, 0.9, 1, f_cal=F_SURVEY, f_cyc=F_SURVEY)["first_life"][0])
cash = []
curves = {}
for la_mo in (12, 18):
    A = la_outlay(la_mo); curves[f"la_{la_mo}"] = A
    for lab, rate in (("cash", None), ("loan 25%", 0.25), ("loan 40%", 0.40)):
        B = lfp_outlay(life_svy, rate); curves[f"lfp_{lab}"] = B
        cash.append(dict(la_life_mo=la_mo, lfp_finance=lab, lfp_life_y=life_svy, upfront_lfp=lfp_cost if rate is None else 0.0,
                         upfront_la=la_cost, monthly_loan=float(B[1] - B[0] - e_grid_lfp) if rate else 0.0,
                         crossover_month=crossover(A, B), saving_10y=float(A[-1] - B[-1])))
print(pd.DataFrame(cash).round(0).to_string(index=False))
la_month_equiv = {str(m): (la_cost - BASE["scrap_la"] * E_LA_STD) / m + e_grid_la for m in (12, 18)}
loan = {str(int(100 * rt)): dict(payment=lfp_cost * (rt / 12) / (1 - (1 + rt / 12) ** -24),
                                 interest=24 * lfp_cost * (rt / 12) / (1 - (1 + rt / 12) ** -24) - lfp_cost) for rt in (0.25, 0.40)}
print("lead-acid monthly equivalent", la_month_equiv, "loan", loan, "LFP electricity", e_grid_lfp)
out["driver_cash"] = dict(rows=cash, e_month_la=e_grid_la, e_month_lfp=e_grid_lfp, la_set=la_cost, lfp_pack_and_charger=lfp_cost,
                          la_month_equiv=la_month_equiv, loan=loan, lfp_life_y=life_svy)

save_json(out, "review5.json")

# ------------------------------------------------------------------ figure 13: break-even map and driver cash outlay
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.1))
x = Lg
med = Bm; q25 = [r["be_mc_mo"]["q25"] for r in bmap]; q75 = [r["be_mc_mo"]["q75"] for r in bmap]
l95 = [r["be_mc_mo"]["lo95"] for r in bmap]; h95 = [r["be_mc_mo"]["hi95"] for r in bmap]
ax.axhspan(12, 18, color=C["red"], alpha=0.12, lw=0); ax.axhspan(18, 24, color=C["orange"], alpha=0.12, lw=0)
ax.fill_between(x, l95, h95, color=C["blue"], alpha=0.15, lw=0, label="95% interval")
ax.fill_between(x, q25, q75, color=C["blue"], alpha=0.3, lw=0, label="interquartile")
ax.plot(x, med, color=C["blue"], lw=1.6, label="median")
s11 = load_json("breakeven_life_sobol.json")["breakeven_life_mc"]
mk = {"nominal (x1.00)": "nominal", "280 Ah cell": "280 Ah", "Sadil cells (x1.61)": "Sadil", "field-anchored (x1.76)": "survey", "poor (x2.50)": "poor"}
for r_ in s11:
    if r_["strategy"] != "scheduled":
        continue
    lab = next((v for k, v in mk.items() if r_["lfp_case"].startswith(k)), None)
    if lab is None:
        continue
    ax.plot(r_["lfp_life_y"]["median"], r_["life_be_mo"]["median"], "o", ms=3.5, color="k")
    ax.annotate(lab, (r_["lfp_life_y"]["median"], r_["life_be_mo"]["median"]), xytext=(3, -8), textcoords="offset points", fontsize=6.3)
ax.axvline(L_bh, color=C["green"], ls="--", lw=1)
ax.text(L_bh * 1.08, 110, "780 FEC", fontsize=6.3, color=C["green"], rotation=90, va="top")
_bm = out["bharathamani"]
ax.plot(_bm["mc_mult_lfp_life_y"]["median"], _bm["mc_mult"]["median"], "s", ms=3.5, color=C["green"])
ax.annotate(f"e-rickshaw test (x{m_bh:.2f})", (_bm["mc_mult_lfp_life_y"]["median"], _bm["mc_mult"]["median"]),
            xytext=(-4, 2), textcoords="offset points", fontsize=6.3, color=C["green"], ha="right")
ax.text(0.03, 14.5, "flooded sets, reported 12-18", fontsize=6.3, ha="left", transform=ax.get_yaxis_transform())
ax.text(0.03, 20.5, "sellers' claims to 24", fontsize=6.3, ha="left", transform=ax.get_yaxis_transform())
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks([0.5, 1, 2, 4, 8, 12]); ax.set_xticklabels(["0.5", "1", "2", "4", "8", "12"])
ax.set_yticks([3, 6, 12, 24, 48, 96]); ax.set_yticklabels(["3", "6", "12", "24", "48", "96"])
ax.set_xlim(0.45, 14); ax.set_ylim(2.5, 130)
ax.set_xlabel("LFP pack life (years)"); ax.set_ylabel("Break-even flooded-set life (months)")
ax.legend(fontsize=6.3, loc="lower right", frameon=False); ax.set_title("(a)", fontsize=8, loc="left")
yrs = months / 12
bx.plot(yrs, curves["la_12"] / 1000, color=C["red"], lw=1.4, label="lead-acid, 12-month sets")
bx.plot(yrs, curves["la_18"] / 1000, color=C["red"], lw=1.4, ls="--", label="lead-acid, 18-month sets")
bx.plot(yrs, curves["lfp_cash"] / 1000, color=C["blue"], lw=1.4, label="LFP (survey-anchored), cash")
bx.plot(yrs, curves["lfp_loan 40%"] / 1000, color=C["blue"], lw=1.4, ls=":", label="LFP, 24-month loan at 40%")
bx.set_xlabel("Years"); bx.set_ylabel("Cumulative outlay (thousand Tk)")
bx.set_xlim(0, 10); bx.set_ylim(0, None)
bx.legend(fontsize=6.3, loc="upper left", frameon=False); bx.set_title("(b)", fontsize=8, loc="left")
fig.tight_layout(); savefig(fig, "fig13_breakeven_map_cash")
print("done")
