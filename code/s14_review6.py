"""Step 14 (review 6): further analyses requested in the sixth review.

(a) Three physically defined driving scenarios (low / typical / high demand) with their energy and battery stress.
(b) Alternative lead-acid ageing assumptions (DoD weighting, strong heat effect, partial-state-of-charge damage,
    incomplete recharge) and their effect on the predicted set life and on the break-even set life.
(c) Explicit ownership-cost scenarios for LFP (BMS replacement, charger replacement, early failure without warranty,
    no residual value, disposal cost, loan finance) and a higher lead-acid scrap credit. All cost levels are
    assumptions, labelled as such; none is a market quotation.
(d) The charging-schedule effect under different ambient temperatures, solar heating, daily demand (rest SOC),
    operating days and charger efficiency.
(e) Probability that LFP is cheaper when the LFP fade multiplier is drawn from the transfer errors actually observed
    on the three external cell types, and lead-acid life from the reported 8-18 (8-24) months.
(f) Sources of uncertainty separated: fade parameters (bootstrap), observed transfer error, model form (square-root
    form), and usage/climate inputs; identifiability of the fade parameters (bootstrap correlations).
(g) Cell-to-cell variability: a 16-cell series pack whose capacity is set by its fastest-fading cell.
(h) Resistance growth: efficiency, minimum cell voltage and temperature rise with pack resistance x1.34-3.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from common import save_json, load_json, RES, PROC, SEED
import packsim
from lifesim import sim_lfp, sim_la, n100_for_life, BASE, E_LFP_STD, E_LA_STD, WEEKS_COST

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 230)
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
RANGES = load_json("uncertainty.json")["ranges"]; names = list(RANGES)
lo = np.array([v[0] for v in RANGES.values()]); hi = np.array([v[1] for v in RANGES.values()])
F_SURVEY = 1.76
sv = load_json("sadil_validation.json"); bv = load_json("bath280_validation.json"); bh = load_json("bharathamani_validation.json")
M_SADIL = [r["ratio"] if "ratio" in r else r["loss_meas"] / r["loss_pred"] for r in sv["tests"] if r["T_set"] == 25]
M_BATH = [bv["multiplier_end"]]
M_BHAR = bh["clipped 0.2C"]["implied_mult_cells123"]
vf = load_json("vilsen_validation.json")
M_FORK = [vf[c]["ratio_end"] for c in ("cell2", "cell3")]          # forklift cells at 40 and 35 degC (cell 1, 45 degC, excluded as for Sadil)
M_EXT = {"Sadil cells": M_SADIL, "280 Ah cell": M_BATH, "e-rickshaw cells": M_BHAR, "180 Ah forklift cells": M_FORK}
sq = load_json("benchmark_sqrt.json")
P_SQRT = (np.r_[sq["p_cal_sqrt"], 0.5], np.r_[sq["p_cyc_sqrt"], 0.5])
out = {}


def summ(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return dict(median=float(np.median(a)), lo95=float(np.percentile(a, 2.5)), hi95=float(np.percentile(a, 97.5)))


def disc_t(t, r=BASE["r"]):
    return (1 + r) ** (-np.asarray(t, float))


NF = np.geomspace(25, 40000, 1500)


def be_from_target(tgt, la_kw=None, E_la=E_LA_STD):
    """Lead-acid set life (months) at which the lead-acid LCOS equals the LFP LCOS tgt (deterministic)."""
    o = sim_la(np.full(NF.size, E_la), N100=NF, **(la_kw or {}))
    ok = o["lcos"] <= tgt
    i = int(np.argmax(ok))
    return float(12 * o["first_life"][i]) if ok.any() and o["first_life"][i] < 15 else float("nan")


def be_det(lfp_kw=None, la_kw=None, strategy=1, E_lfp=E_LFP_STD, E_la=E_LA_STD):
    return be_from_target(sim_lfp(E_lfp, 0.9, strategy, **(lfp_kw or {}))["lcos"][0], la_kw, E_la)


# ================================================================ (a) driving scenarios
dc = load_json("duty_cycle.json")
SCALE = dc["energy_scale"]; STOP = dc["stop_scale"]
CRR, CDA, RHO, G, ETA = dc["crr"], dc["cda"], 1.2, 9.81, dc["eta_dt"]


def cycle(acc, seed=SEED):
    rng = np.random.default_rng(seed)
    v = []
    while len(v) < 3600:
        v_cr = rng.uniform(15, 25) / 3.6; t_cr = rng.uniform(20, 120); t_stop = rng.uniform(10, 90)
        mt = list(np.arange(0, v_cr / acc, 1.0) * acc) + [v_cr] * int(t_cr) + list(v_cr - np.arange(0, v_cr / 0.8, 1.0) * 0.8)
        v += list(np.clip(mt, 0, None)) + [0.0] * int(int(t_stop) * STOP)
    return np.array(v[:3600])


def power(v, mass):
    a = np.diff(v, prepend=0.0)
    F = mass * a + mass * G * CRR * (v > 0) + 0.5 * RHO * CDA * v ** 2
    Pw = F * v
    return np.where(Pw > 0, Pw / ETA, 0.0) * SCALE          # same scale factor as the base cycle (34 Wh/km at 560 kg)


SCEN = [  # label, gross mass (kg), acceleration (m/s2), driving hours per day, operating days per week, description
    ("Low demand", 300 + 65 + 65, 0.5, 6.0, 6.0, "driver + 1 passenger, 6 h shift, 6 days a week"),
    ("Typical (base)", 300 + 65 + 3 * 65, 0.5, 8.0, 7.0, "driver + 3 passengers, 8 h shift, every day"),
    ("High demand", 300 + 65 + 5 * 65, 0.8, 10.0, 7.0, "driver + 5 passengers, harder acceleration, 10 h shift, every day"),
]
v_base = cycle(0.5); P_base = power(v_base, 560)
scen = []
for lab, mass, acc, hrs, days, desc in SCEN:
    v = cycle(acc); P = power(v, mass)
    whkm = P.sum() / 3600 / (v.sum() / 1000)
    km_day = v.mean() * 3.6 * hrs; E_day = whkm * km_day / 1000
    s = E_day / BASE["E_day"]; E_lfp = E_LFP_STD * s; E_la = E_LA_STD * s
    ps = packsim.simulate_day(np.tile(P, int(hrs)), E_lfp)
    kw = dict(E_day=E_day, km_day=km_day, days=days)
    row = dict(scenario=lab, description=desc, mass_kg=mass, acc=acc, hours=hrs, days_per_week=days, wh_km=whkm,
               km_day=km_day, E_day=E_day, E_lfp=E_lfp, E_la=E_la, dod=ps["dod"], Cmax=ps["Cmax"], Cavg_dis=ps["Cavg_dis"],
               dT_max=ps["dT_max"], eta_rt=ps["eta_rt"], P_peak_W=float(P.max()), annual_fec=E_day / 0.985 / E_lfp * days / 7 * 365)
    la = sim_la(E_la, **kw)
    row.update(la_life_mo=12 * float(la["first_life"][0]), lcos_la=float(la["lcos"][0]))
    for f, tag in ((1.0, "nom"), (F_SURVEY, "svy"), (float(np.mean(M_BHAR)), "erk")):
        o = sim_lfp(E_lfp, 0.9, 1, f_cal=f, f_cyc=f, **kw); u = sim_lfp(E_lfp, 0.9, 0, f_cal=f, f_cyc=f, **kw)
        row[f"life_{tag}"] = float(o["first_life"][0]); row[f"lcos_{tag}"] = float(o["lcos"][0])
        row[f"gain_{tag}"] = float(o["first_life"][0] / u["first_life"][0] - 1)
        row[f"be_{tag}_mo"] = be_det(dict(f_cal=f, f_cyc=f, **kw), kw, E_lfp=E_lfp, E_la=E_la)
    # imposed LFP life: ratio of LFP pack life to break-even set life (price-ratio reading)
    row["be_ratio_L3"] = 3.0 / (be_det(dict(life_cap=3.0, **kw), kw, E_lfp=E_lfp, E_la=E_la) / 12)
    scen.append(row)
dfs = pd.DataFrame(scen)
print(dfs.drop(columns="description").round(3).to_string(index=False))
out["driving_scenarios"] = scen

# ================================================================ (b) lead-acid ageing alternatives
la_var = [
    ("Base: throughput, k = 1, T2 = 25 K", {}, 400.0),
    ("DoD-weighted, k = 1.3", dict(k_la=1.3), 400.0),
    ("Strong heat effect, T2 = 12 K", dict(T2_la=12.0), 400.0),
    ("PSOC / sulfation: damage x1.5 (assumed)", {}, 400.0 / 1.5),
    ("PSOC / sulfation: damage x2 (assumed)", {}, 200.0),
    ("Incomplete recharge: usable capacity 0.80 instead of 0.90", dict(u_la=0.80), 400.0),
    ("Charging losses: efficiency 0.70", dict(eta_la=0.70), 400.0),
    ("Charging losses: efficiency 0.65", dict(eta_la=0.65), 400.0),
]
lav = []
for lab, kw, n100 in la_var:
    la = sim_la(E_LA_STD, N100=n100, **kw)
    row = dict(variant=lab, la_life_mo=12 * float(la["first_life"][0]), lcos_la=float(la["lcos"][0]))
    for f, tag in ((F_SURVEY, "svy"), (bv["multiplier_end"], "bath"), (float(np.mean(M_BHAR)), "erk")):
        row[f"be_{tag}_mo"] = be_det(dict(f_cal=f, f_cyc=f), kw)
    lav.append(row)
print(pd.DataFrame(lav).round(2).to_string(index=False))
out["leadacid_variants"] = lav

# ================================================================ (c) ownership-cost scenarios
# Sourced levels: BMS Tk 10,590 = DALY 16S 48 V 100 A LiFePO4 BMS, BDTronics retail, accessed 13 Dec 2026;
# loan 27% = effective rate of NGO loans advertised at 15% flat (BIDS, reported by bdnews24, 13 Oct 2026);
# 24% = MRA microcredit ceiling, reducing balance (circular of 9 Sep 2019); 55% = mid-point of the 50-60%
# charged by moneylenders (same BIDS report). Charger interval, disposal cost and month-6 failure are assumed.
ASSUME = dict(bms_tk=10590.0, charger_every_y=3.0, disposal_tk=2000.0, loan_rate=0.27, loan_rate_hi=0.55,
              loan_months=24, infant_month=6)
pack_tk = E_LFP_STD * BASE["price_lfp"]; C0 = pack_tk + BASE["charger_lfp"]


def lfp_scenario(f, items):
    o = sim_lfp(E_LFP_STD, 0.9, 1, f_cal=f, f_cyc=f, record=True)
    L = float(o["first_life"][0]); epv = float(o["energy_pv"][0])
    repl = [k * L for k in range(1, 40) if k * L < 10]               # pack replacements inside the cost window
    d = 0.0
    if "bms" in items:        # one BMS replacement half-way through each pack's life
        d += sum(ASSUME["bms_tk"] * disc_t(t) for t in [L / 2 + k * L for k in range(40)] if t < 10)
    if "charger" in items:    # charger replaced every 3 years
        d += sum(BASE["charger_lfp"] * disc_t(t) for t in np.arange(ASSUME["charger_every_y"], 10, ASSUME["charger_every_y"]))
    if "infant" in items:     # first pack fails at month 6 and is not covered by a warranty (upper bound: later
        d += pack_tk * disc_t(ASSUME["infant_month"] / 12)           # replacements are not shifted)
    if "no_residual" in items:
        soh10 = float(o["traj"][WEEKS_COST - 1][0])
        d += np.clip((soh10 - 0.8) / 0.2, 0, 1) * pack_tk * disc_t(10)
    if "disposal" in items:
        d += sum(ASSUME["disposal_tk"] * disc_t(t) for t in repl)
    if "loan" in items or "loan_hi" in items:   # initial pack and charger on a 24-month loan instead of cash
        i = ASSUME["loan_rate_hi" if "loan_hi" in items else "loan_rate"] / 12; pay = C0 * i / (1 - (1 + i) ** -ASSUME["loan_months"])
        d += sum(pay * disc_t(m / 12) for m in range(1, ASSUME["loan_months"] + 1)) - C0
    return float(o["lcos"][0]) + d / epv, L


ECON = [
    ("Base (model as in Section 3.6)", [], {}),
    ("BMS replaced once per pack, Tk 10,590", ["bms"], {}),
    ("Charger replaced every 3 years", ["charger"], {}),
    ("First pack fails at month 6, no warranty", ["infant"], {}),
    ("No residual value at year 10", ["no_residual"], {}),
    ("LFP disposal Tk 2,000 per pack; lead-acid scrap at Tk 160/kg", ["disposal"], dict(scrap_la=4160.0)),
    ("Pack and charger on a 24-month NGO loan at 27%", ["loan"], {}),
    ("Pack and charger on a 24-month moneylender loan at 55%", ["loan_hi"], {}),
    ("All of the above", ["bms", "charger", "infant", "no_residual", "disposal", "loan"], dict(scrap_la=4160.0)),
]
econ = []
for lab, items, la_kw in ECON:
    row = dict(scenario=lab)
    for f, tag in ((1.0, "nom"), (bv["multiplier_end"], "bath"), (F_SURVEY, "svy")):
        tgt, L = lfp_scenario(f, items)
        row[f"lcos_{tag}"] = tgt; row[f"be_{tag}_mo"] = be_from_target(tgt, la_kw)
    econ.append(row)
print(pd.DataFrame(econ).round(2).to_string(index=False))
out["economic_scenarios"] = dict(rows=econ, assumptions=ASSUME)

# ================================================================ (d) charging schedule under different conditions
COND = [
    ("Base (Dhaka normals, 3.54 kWh/day, 7 d/week)", {}),
    ("Ambient -2 K", dict(dT_amb=-2.0)), ("Ambient +2 K", dict(dT_amb=2.0)), ("Ambient +4 K", dict(dT_amb=4.0)),
    ("Daytime solar heating, 10 K peak", dict(dT_solar=10.0)),
    ("Daily demand 2.0 kWh (rest SOC 0.61)", dict(E_day=2.0, km_day=2.0 / 0.034)),
    ("Daily demand 2.65 kWh (rest SOC 0.47)", dict(E_day=2.65, km_day=2.65 / 0.034)),
    ("Daily demand 4.04 kWh (rest SOC 0.20)", dict(E_day=4.04, km_day=4.04 / 0.034)),
    ("6 operating days per week", dict(days=6.0)),
    ("Charger efficiency 0.85", dict(eta_charger=0.85)), ("Charger efficiency 0.95", dict(eta_charger=0.95)),
]
chg = []
for lab, kw in COND:
    for f, tag in ((1.0, "nominal"), (F_SURVEY, "survey-anchored")):
        U = sim_lfp(E_LFP_STD, 0.9, 0, f_cal=f, f_cyc=f, **kw); U1 = sim_lfp(E_LFP_STD, 0.9, 0, f_cal=f, f_cyc=f, c_rate_ch_lfp=0.1, **kw)
        S = sim_lfp(E_LFP_STD, 0.9, 1, f_cal=f, f_cyc=f, **kw); S20 = sim_lfp(E_LFP_STD, 0.9, 3, f_cal=f, f_cyc=f, soc_mid=0.2, **kw)
        E_day = kw.get("E_day", BASE["E_day"])
        chg.append(dict(condition=lab, cells=tag, rest_soc=1 - E_day / 0.985 / E_LFP_STD,
                        life_U=float(U["first_life"][0]), life_S=float(S["first_life"][0]),
                        gain_S_vs_U=float(S["first_life"][0] / U["first_life"][0] - 1),
                        gain_S_vs_U01=float(S["first_life"][0] / U1["first_life"][0] - 1),
                        gain_S20_vs_U=float(S20["first_life"][0] / U["first_life"][0] - 1),
                        lcos_gain_S_vs_U=float(1 - S["lcos"][0] / U["lcos"][0])))
dfc = pd.DataFrame(chg); print(dfc.round(3).to_string(index=False))
out["charging_conditions"] = chg

# ================================================================ Monte Carlo samples (same design and seed as s11/s12)
N = 4000
rng = np.random.default_rng(SEED)
Uu = norm.cdf(rng.standard_normal((N, len(names))))
idx = rng.integers(0, len(boot), N)
X = lo + (hi - lo) * Uu
d = {k: X[:, i] for i, k in enumerate(names)}
E_day = d["wh_km"] * d["km_day"] / 1000; s = E_day / BASE["E_day"]
CM = dict(E_day=E_day, km_day=d["km_day"], dT_amb=d["dT_amb"], tariff=d["tariff"], r=d["r"])
LA_KW = dict(price_la=d["price_la"], k_la=d["k_la"], T2_la=d["T2_la"], eta_la=d["eta_la"], scrap_la=d["scrap_la"])

# ================================================================ (e) probability under the observed transfer errors
rng2 = np.random.default_rng(SEED + 6)
ds_pick = rng2.integers(0, len(M_EXT), N)
keys = list(M_EXT)
m_obs = np.array([rng2.choice(M_EXT[keys[k]]) for k in ds_pick])
lfp_by = {}
for tag, m in [("pooled", m_obs)] + [(k, np.full(N, float(np.mean(v)))) for k, v in M_EXT.items()]:
    lfp_by[tag] = sim_lfp(E_LFP_STD * s, 0.9, 1, p_cal=boot[idx, :5], p_cyc=boot[idx, 5:], f_cal=m, f_cyc=m,
                          price_lfp=d["price_lfp"], charger_lfp=d["charger_lfp"], **CM)
prob = []
for la_rng in ((8, 18), (8, 24)):
    la_mo = rng2.uniform(*la_rng, N)
    n100 = n100_for_life(la_mo / 12, E_LA_STD * s, E_day=E_day, dT_amb=d["dT_amb"], T2_la=d["T2_la"], k_la=d["k_la"])
    la = sim_la(E_LA_STD * s, N100=n100, **LA_KW, **CM)
    for tag, o in lfp_by.items():
        prob.append(dict(la_range_mo=list(la_rng), lfp_multiplier=tag, p_lfp_cheaper=float(np.mean(o["lcos"] < la["lcos"])),
                         lfp_life_y=summ(o["first_life"]), la_life_mo=summ(12 * la["first_life"])))
        print(la_rng, tag, round(prob[-1]["p_lfp_cheaper"], 3), {k: round(v, 2) for k, v in prob[-1]["lfp_life_y"].items()})
out["probability_observed_transfer"] = dict(rows=prob, multipliers={k: list(map(float, v)) for k, v in M_EXT.items()})

# ================================================================ (f) uncertainty sources separated (LFP life, scheduled, 5.12 kWh)
src = []
for f, tag in ((1.0, "nominal"), (F_SURVEY, "survey-anchored")):
    o = sim_lfp(E_LFP_STD, 0.9, 1, p_cal=boot[:, :5], p_cyc=boot[:, 5:], f_cal=f, f_cyc=f, n=len(boot))
    src.append(dict(source="Fade parameters (351 bootstrap sets)", cells=tag, life_y=summ(o["first_life"])))
    o = sim_lfp(E_LFP_STD * s, 0.9, 1, f_cal=f, f_cyc=f, E_day=E_day, km_day=d["km_day"], dT_amb=d["dT_amb"])
    src.append(dict(source="Usage and climate (demand, distance, temperature; packs scaled)", cells=tag, life_y=summ(o["first_life"])))
allm = sorted(sum(M_EXT.values(), []))
o = sim_lfp(E_LFP_STD, 0.9, 1, f_cal=np.array(allm), f_cyc=np.array(allm))
src.append(dict(source="Observed transfer error (%d external cells, x%.2f-%.2f)" % (len(allm), allm[0], allm[-1]), cells="-",
                life_y=dict(median=float(np.median(o["first_life"])), lo95=float(o["first_life"].min()), hi95=float(o["first_life"].max()))))
osq_S = sim_lfp(E_LFP_STD, 0.9, 1, p_cal=P_SQRT[0], p_cyc=P_SQRT[1]); osq_U = sim_lfp(E_LFP_STD, 0.9, 0, p_cal=P_SQRT[0], p_cyc=P_SQRT[1])
oS = sim_lfp(E_LFP_STD, 0.9, 1); oU = sim_lfp(E_LFP_STD, 0.9, 0)
src.append(dict(source="Model form: square-root form instead of free exponents", cells="nominal",
                life_y=dict(median=float(osq_S["first_life"][0]), lo95=float("nan"), hi95=float("nan")),
                life_proposed=float(oS["first_life"][0]),
                sched_gain_sqrt=float(osq_S["first_life"][0] / osq_U["first_life"][0] - 1),
                sched_gain_proposed=float(oS["first_life"][0] / oU["first_life"][0] - 1)))
for r in src:
    print(r)
C = np.corrcoef(boot.T); nm = load_json("fade_fit.json")["names"]
pairs = sorted([(abs(C[i, j]), nm[i], nm[j], C[i, j]) for i in range(10) for j in range(i + 1, 10)], reverse=True)
corr = [dict(a=a, b=b, r=float(r)) for _, a, b, r in pairs if abs(r) >= 0.7]
print("bootstrap |r| >= 0.7:", [(c["a"], c["b"], round(c["r"], 2)) for c in corr])
out["uncertainty_sources"] = dict(rows=src, boot_corr_strong=corr)

# ================================================================ (g) cell-to-cell variability (weakest cell sets pack capacity)
rng3 = np.random.default_rng(SEED + 7)
NP = 2000
c2c = []
for sig in (0.0, 0.02, 0.05, 0.10, 0.15):
    z = rng3.standard_normal((NP, 16))
    m_pack = np.exp(sig * z).max(1)
    for f, tag in ((1.0, "nominal"), (F_SURVEY, "survey-anchored")):
        o = sim_lfp(E_LFP_STD, 0.9, 1, f_cal=f * m_pack, f_cyc=f * m_pack, n=NP)
        c2c.append(dict(sigma=sig, cells=tag, m_pack_median=float(np.median(m_pack)), life_y=summ(o["first_life"])))
base_c2c = {r["cells"]: r["life_y"]["median"] for r in c2c if r["sigma"] == 0}
for r in c2c:
    r["life_ratio"] = r["life_y"]["median"] / base_c2c[r["cells"]]
print(pd.DataFrame([dict(sigma=r["sigma"], cells=r["cells"], m=r["m_pack_median"], life=r["life_y"]["median"], ratio=r["life_ratio"]) for r in c2c]).round(3).to_string(index=False))
out["cell_to_cell"] = dict(rows=c2c, observed_spread=dict(sadil_25C=[float(min(M_SADIL)), float(max(M_SADIL))], bharathamani=[float(min(M_BHAR)), float(max(M_BHAR))]))

# ================================================================ (h) resistance growth
R0Q0, R1Q0 = packsim.R0Q, packsim.R1Q
P_hi = None
for lab, mass, acc, hrs, days, desc in SCEN:
    if lab == "High demand":
        P_hi = (power(cycle(acc), mass), hrs)
rg = []
for fac in (1.0, 1.34, 2.0, 3.0):
    packsim.R0Q, packsim.R1Q = R0Q0 * fac, R1Q0 * fac
    for duty, P, hrs, E in (("typical", P_base, 8, E_LFP_STD), ("high demand", P_hi[0], int(P_hi[1]), E_LFP_STD * scen[2]["E_day"] / BASE["E_day"])):
        r = packsim.simulate_day(np.tile(P, hrs), E, soh=0.8, soc0=1.0)
        rg.append(dict(R_factor=fac, duty=duty, E_nom=E, eta_rt=r["eta_rt"], vmin_cell=r["vmin_cell"], dT_max=r["dT_max"], dod=r["dod"]))
packsim.R0Q, packsim.R1Q = R0Q0, R1Q0
dfr = pd.DataFrame(rg)
eta0 = dfr[(dfr.R_factor == 1.0) & (dfr.duty == "typical")].eta_rt.iloc[0]
dfr["dLCOS_tk_kwh"] = BASE["tariff"] / BASE["eta_charger"] * (1 / dfr.eta_rt - 1 / eta0)
print(dfr.round(4).to_string(index=False))
out["resistance_growth"] = dfr.to_dict("records")

save_json(out, "review6.json")
