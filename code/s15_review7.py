"""Step 15 (review 7): analyses requested in the seventh review.

(a) Lead-acid set types with linked price and life. The press report gives prices and lives by set type: "powder"
    sets Tk 24,000-26,000 lasting 8-12 months, flooded ("water") sets Tk 45,000-60,000 lasting 12-18 months; branded
    12 V 130 Ah batteries retail at Tk 18,500-22,990 each (11,860-14,740 Tk/kWh) and sellers claim up to 24 months.
    The break-even set life is computed for each set type at its own price, deterministically and over the Monte Carlo
    inputs, so that price and life are never combined across types.
(b) System voltage. Five 12 V batteries make a 60 V system and four a 48 V system. Matched pairs: 60 V lead-acid
    (5 x 12 V 100 Ah, 6.0 kWh) against a 20S LFP pack (20S 100 Ah, 6.4 kWh; or 20S 80 Ah, 5.12 kWh); 48 V lead-acid
    (4 x 12 V 100 Ah, 4.8 kWh, or 4 x 12 V 130 Ah, 6.24 kWh) against a 16S 100 Ah pack (5.12 kWh). In the circuit
    model pack losses depend on energy, not on voltage (R0*Q held constant per cell), so a 20S 80 Ah pack behaves like
    the 16S 100 Ah pack; the check below confirms it numerically. The measured current log is also converted at 60 V.
(c) Temperature-aware cell-quality multiplier: the Sadil ratios fall from 1.61 at 25 C to 0.86 at 45 C; the multiplier
    is made to fall linearly with temperature above 25 C, and the constant multiplier with the same Dhaka life is found.
(d) The square-root (fixed-exponent) fade form in the cost model, with the survey anchor re-derived for that form.
(e) Cost horizon (8, 10, 15 years) and residual value (prorated or none).
"""
import os, sys
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from common import save_json, load_json, RES, SEED
import lifesim
import packsim
from lifesim import sim_lfp, sim_la, BASE, E_LFP_STD, E_LA_STD

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 230)
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
RANGES = load_json("uncertainty.json")["ranges"]; names = list(RANGES)
lo = np.array([v[0] for v in RANGES.values()]); hi = np.array([v[1] for v in RANGES.values()])
scj = load_json("scenarios.json"); LIFE_CAP = scj["life_cap_y"]
bv = load_json("bath280_validation.json"); sv = load_json("sadil_validation.json"); bh = load_json("bharathamani_validation.json")
M_BATH = bv["multiplier_end"]; M_SADIL = sv["implied_multiplier_in_domain"]; M_ERK = bh["clipped 0.2C"]["implied_mult_mean"]
F_SURVEY = 1.76
sq = load_json("benchmark_sqrt.json")
P_SQRT = (np.r_[sq["p_cal_sqrt"], 0.5], np.r_[sq["p_cyc_sqrt"], 0.5])
meas = load_json("measured_cycle.json")
out = {}
NF = np.geomspace(25, 40000, 1500)
CASES = [("nominal (x1.00)", dict()), (f"280 Ah cell (x{M_BATH:.2f})", dict(f_cal=M_BATH, f_cyc=M_BATH)),
         ("Sadil cells (x1.61)", dict(f_cal=1.61, f_cyc=1.61)), ("survey-anchored (x1.76)", dict(f_cal=F_SURVEY, f_cyc=F_SURVEY)),
         ("nominal fade, 43.5-month service life", dict(life_cap=LIFE_CAP)), ("poor (x2.50)", dict(f_cal=2.5, f_cyc=2.5)),
         (f"e-rickshaw test cells (x{M_ERK:.2f})", dict(f_cal=M_ERK, f_cyc=M_ERK))]


def summ(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return dict(median=float(np.median(a)), lo95=float(np.percentile(a, 2.5)), hi95=float(np.percentile(a, 97.5)))


def be_from_target(tgt, la_kw=None, E_la=E_LA_STD):
    o = sim_la(np.full(NF.size, E_la), N100=NF, **(la_kw or {}))
    ok = o["lcos"] <= tgt
    i = int(np.argmax(ok))
    return float(12 * o["first_life"][i]) if ok.any() and o["first_life"][i] < 15 else float("nan")


def be_det(lfp_kw=None, la_kw=None, strategy=1, E_lfp=E_LFP_STD, E_la=E_LA_STD):
    return be_from_target(sim_lfp(E_lfp, 0.9, strategy, **(lfp_kw or {}))["lcos"][0], la_kw, E_la)


def mult_for_life(target_y, E_lfp=E_LFP_STD, strategy=0, **kw):
    """Constant fade multiplier at which the pack reaches the target first life (years)."""
    g = lambda f: sim_lfp(E_lfp, 0.9, strategy, f_cal=f, f_cyc=f, **kw)["first_life"][0] - target_y
    return float(brentq(g, 0.3, 8.0, xtol=1e-3))


# ---------------------------------------------------------------- Monte Carlo inputs (same seed and order as step 11)
N = 4000
rng = np.random.default_rng(SEED)
U = norm.cdf(rng.standard_normal((N, len(names))))
idx = rng.integers(0, len(boot), N)
X = lo + (hi - lo) * U
d = {k: X[:, i] for i, k in enumerate(names)}


def be_mc(lfp_kw, E_lfp=E_LFP_STD, E_la=E_LA_STD, price_la=None, scale_demand=True, strategy=1):
    """Break-even lead-acid set life (months) per Monte Carlo sample; price_la overrides the sampled lead-acid price."""
    E_day = d["wh_km"] * d["km_day"] / 1000; s = E_day / BASE["E_day"] if scale_demand else 1.0
    cm = dict(E_day=E_day, km_day=d["km_day"], dT_amb=d["dT_amb"], tariff=d["tariff"], r=d["r"])
    lfp = sim_lfp(E_lfp * s, 0.9, strategy, p_cal=boot[idx, :5], p_cyc=boot[idx, 5:], price_lfp=d["price_lfp"],
                  charger_lfp=d["charger_lfp"], **cm, **lfp_kw)
    tgt = lfp["lcos"]
    pl = d["price_la"] if price_la is None else price_la
    la_kw = dict(price_la=pl, k_la=d["k_la"], T2_la=d["T2_la"], eta_la=d["eta_la"], scrap_la=d["scrap_la"], **cm)
    a = np.full(N, np.log(20.0)); b = np.full(N, np.log(60000.0))
    for _ in range(28):
        m = 0.5 * (a + b)
        ok = sim_la(E_la * s, n=N, N100=np.exp(m), **la_kw)["lcos"] <= tgt
        b = np.where(ok, m, b); a = np.where(ok, a, m)
    la = sim_la(E_la * s, n=N, N100=np.exp(b), **la_kw)
    life = np.where(la["first_life"] >= 15, np.nan, la["first_life"])
    return 12 * life, lfp["first_life"]


# ================================================================ (a) lead-acid set types: linked price and life
SET = 6.0
TYPES = [  # label, price per set (Tk) low/high, reported life (months) low/high, source
    ("Powder set", 24000, 26000, 8, 12, "bdnews2026: Tk 24,000-26,000 per set; 8-12 months"),
    ("Flooded (water) set", 45000, 60000, 12, 18, "bdnews2026: Tk 45,000-60,000 per set; 12-18 months"),
    ("Branded 130 Ah batteries", 11860 * SET, 14740 * SET, 18, 24, "bdstall2026 retail Tk 18,500-22,990 per 12 V 130 Ah; sellers' claims up to 24 months"),
]
types = []
for lab, p_lo, p_hi, l_lo, l_hi, src in TYPES:
    pk_lo, pk_hi = p_lo / SET, p_hi / SET; pk = 0.5 * (pk_lo + pk_hi)
    row = dict(set_type=lab, price_set_lo=p_lo, price_set_hi=p_hi, price_kwh=pk, life_lo_mo=l_lo, life_hi_mo=l_hi, source=src,
               upfront_ratio=(E_LFP_STD * BASE["price_lfp"] + BASE["charger_lfp"]) / (pk * SET),
               replacement_ratio=E_LFP_STD * BASE["price_lfp"] / (max(pk - BASE["scrap_la"], 0.0) * SET))
    for cl, kw in CASES:
        row[f"be_det_{cl}"] = be_det(kw, dict(price_la=pk))
        row[f"be_det_U_{cl}"] = be_det(kw, dict(price_la=pk), strategy=0)
    # imposed LFP lives: break-even ratio (LFP life / break-even set life), deterministic
    for L in (2.0, 3.0, 4.0, 6.0):
        be = be_det(dict(life_cap=L), dict(price_la=pk))
        row[f"ratio_L{L:g}"] = L * 12 / be if np.isfinite(be) else float("nan")
    # Monte Carlo: lead-acid price drawn uniformly within this type's own range (others as in step 11)
    pl = pk_lo + (pk_hi - pk_lo) * U[:, names.index("price_la")]
    for cl, kw in CASES:
        if cl.startswith(("nominal (", "poor")):
            continue
        life, _ = be_mc(kw, price_la=pl)
        row[f"be_mc_{cl}"] = summ(life); row[f"be_mc_unres_{cl}"] = float(np.mean(~np.isfinite(life)))
    # imposed LFP life of 3 years: Monte Carlo ratio
    life3, _ = be_mc(dict(life_cap=3.0), price_la=pl)
    row["ratio_mc_L3"] = summ(36.0 / life3)
    # LFP pack life needed to beat the reported lives of this type (deterministic, scheduled, imposed life)
    Ls = np.array([0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12])
    B = np.array([be_det(dict(life_cap=L), dict(price_la=pk)) for L in Ls])
    ok = np.isfinite(B)
    def _need(m):
        if ok.sum() < 2 or m < B[ok].min():
            return float("nan")
        j = int(np.searchsorted(B[ok], m))          # bracket on the coarse grid, then solve exactly
        a, b = Ls[ok][max(j - 1, 0)], Ls[ok][min(j, ok.sum() - 1)]
        if a == b:
            return float(a)
        return float(brentq(lambda L: be_det(dict(life_cap=L), dict(price_la=pk)) - m, a, b, xtol=1e-3))
    row["lfp_life_needed_y"] = {str(m): _need(m) for m in (l_lo, l_hi)}
    types.append(row)
    print(lab, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items() if not isinstance(v, dict)})
    print("   MC:", {k: (round(v["median"], 1), round(v["lo95"], 1), round(v["hi95"], 1)) for k, v in row.items() if isinstance(v, dict) and "median" in v})
    print("   LFP life needed:", row["lfp_life_needed_y"])
out["set_types"] = types

# ================================================================ (b) system voltage: matched pairs
# circuit-model check: a 20S 80 Ah pack and a 16S 100 Ah pack of the same energy have the same losses
from common import PROC
Psyn = pd.read_csv(os.path.join(PROC, "rickshaw_cycle_1h.csv")).P_batt_W.values
chk = {}
for ns, lab in ((16, "16S 100 Ah"), (20, "20S 80 Ah")):
    packsim.NS = ns
    r = packsim.simulate_day(np.tile(Psyn, 8), E_LFP_STD)
    chk[lab] = dict(eta_rt=float(r["eta_rt"]), dT_max=float(r["dT_max"]), Cmax=float(r["Cmax"]), dod=float(r["dod"]))
packsim.NS = 16
print("voltage invariance check:", chk)
out["voltage_invariance"] = chk

E_DAY_48 = 3.54 * 4.8 / 6.0          # demand at which four 100 Ah batteries run at the five-battery DoD
PAIRS = [  # label, LFP kWh, lead-acid kWh, demand overrides
    ("Energy-matched base: 6.0 kWh set vs 5.12 kWh LFP (16S 100 Ah at 48 V or 20S 80 Ah at 60 V)", E_LFP_STD, 6.0, {}),
    ("60 V: five 12 V 100 Ah (6.0 kWh) vs 20S 100 Ah LFP (6.4 kWh)", 6.4, 6.0, {}),
    ("48 V: four 12 V 100 Ah (4.8 kWh) vs 16S 100 Ah LFP (5.12 kWh), base demand", E_LFP_STD, 4.8, {}),
    (f"48 V: four 12 V 100 Ah (4.8 kWh) vs 16S 100 Ah LFP (5.12 kWh), demand {E_DAY_48:.2f} kWh/day", E_LFP_STD, 4.8,
     dict(E_day=E_DAY_48, km_day=E_DAY_48 / 0.034)),
    ("48 V: four 12 V 130 Ah (6.24 kWh) vs 16S 100 Ah LFP (5.12 kWh)", E_LFP_STD, 6.24, {}),
]
pairs = []
for lab, El, Ea, kw in PAIRS:
    la = sim_la(Ea, **kw)
    row = dict(pair=lab, E_lfp=El, E_la=Ea, E_day=kw.get("E_day", BASE["E_day"]),
               la_life_mo=12 * float(la["first_life"][0]), lcos_la=float(la["lcos"][0]),
               upfront_ratio=(El * BASE["price_lfp"] + BASE["charger_lfp"]) / (Ea * BASE["price_la"]))
    f_svy_pack = mult_for_life(LIFE_CAP, E_lfp=El, **kw)      # survey anchor re-derived for this pack and demand
    row["f_survey_rederived"] = f_svy_pack
    for cl, ckw in CASES + [("survey-anchored, re-derived", dict(f_cal=f_svy_pack, f_cyc=f_svy_pack))]:
        o = sim_lfp(El, 0.9, 1, **ckw, **kw)
        row[f"life_{cl}"] = float(o["first_life"][0]); row[f"lcos_{cl}"] = float(o["lcos"][0])
        row[f"be_{cl}"] = be_det(dict(**ckw, **kw), kw, E_lfp=El, E_la=Ea)
    be3 = be_det(dict(life_cap=3.0, **kw), kw, E_lfp=El, E_la=Ea)
    row["ratio_L3"] = 36.0 / be3 if np.isfinite(be3) else float("nan")
    if not kw:   # Monte Carlo for the pairs at the sampled demand (both packs scaled with demand)
        for cl, ckw in (("survey-anchored (x1.76)", dict(f_cal=F_SURVEY, f_cyc=F_SURVEY)), (f"280 Ah cell (x{M_BATH:.2f})", dict(f_cal=M_BATH, f_cyc=M_BATH))):
            life, _ = be_mc(ckw, E_lfp=El, E_la=Ea)
            row[f"be_mc_{cl}"] = summ(life)
    pairs.append(row)
    print(lab, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items() if not isinstance(v, (dict, str))})
out["voltage_pairs"] = pairs

# measured log at 60 V: power and daily energy scale with voltage
E48 = meas["measured"]["E_day_kWh"]; E60 = E48 * 60 / 48
P48 = meas["measured"]["P_mean_W"]
s60 = E60 / BASE["E_day"]
kw60 = dict(E_day=E60, km_day=BASE["km_day"])
log60 = dict(E_day_48=E48, E_day_60=E60, P_mean_60=P48 * 60 / 48, E_lfp_needed=E_LFP_STD * s60, E_la_needed=E_LA_STD * s60,
             base_pack_feasible=bool(not sim_lfp(E_LFP_STD, 0.9, 1, **kw60)["infeasible"][0]),
             la_base_life_mo=12 * float(sim_la(E_LA_STD, **kw60)["first_life"][0]))
for cl, ckw in CASES:
    log60[f"be_scaled_{cl}"] = be_det(dict(**ckw, **kw60), kw60, E_lfp=E_LFP_STD * s60, E_la=E_LA_STD * s60)
be3 = be_det(dict(life_cap=3.0, **kw60), kw60, E_lfp=E_LFP_STD * s60, E_la=E_LA_STD * s60)
log60["ratio_L3_scaled"] = 36.0 / be3
print("log at 60 V:", log60)
out["log_60V"] = log60

# ================================================================ (c) temperature-aware multiplier
r45 = float(np.mean([x for x in sv["ratio_meas_pred"] if x < 1]))
beta = (r45 / M_SADIL - 1) / 20.0
tm = dict(m25=M_SADIL, m45=r45, beta=beta)
for lab, m in (("Sadil cells", M_SADIL), ("e-rickshaw test cells (pattern transferred)", M_ERK)):
    for st, sl in ((1, "S"), (0, "U")):
        o = sim_lfp(E_LFP_STD, 0.9, st, f_cal=m, f_cyc=m, mT_beta=beta)
        L = float(o["first_life"][0])
        tm[f"{lab}_life_{sl}"] = L
        tm[f"{lab}_equiv_const_{sl}"] = mult_for_life(L, strategy=st)
    tm[f"{lab}_be"] = be_det(dict(f_cal=m, f_cyc=m, mT_beta=beta))
    tm[f"{lab}_gain"] = tm[f"{lab}_life_S"] / tm[f"{lab}_life_U"] - 1
print("temperature-aware multiplier:", tm)
out["temperature_multiplier"] = tm

# ================================================================ (d) square-root form in the cost model
sqr = {}
f_svy_sqrt = mult_for_life(LIFE_CAP, p_cal=P_SQRT[0], p_cyc=P_SQRT[1])
mc = load_json("model_comparison.json")
sq_row = [r for r in mc["table"] if r["model"].lower().startswith("sqrt") or "square" in r["model"].lower()]
sadil_sqrt = float(np.mean(sq_row[0]["sadil_ratio"])) if sq_row else float("nan")
bath_sqrt = float(sq_row[0]["bath_ratio"]) if sq_row else float("nan")
for lab, f in (("nominal", 1.0), ("280 Ah cell (sqrt ratio)", bath_sqrt), ("Sadil cells (sqrt ratio)", sadil_sqrt), ("survey-anchored (re-derived)", f_svy_sqrt)):
    if not np.isfinite(f):
        continue
    kw = dict(p_cal=P_SQRT[0], p_cyc=P_SQRT[1])
    o = sim_lfp(E_LFP_STD, 0.9, 1, f_cal=f, f_cyc=f, **kw); u = sim_lfp(E_LFP_STD, 0.9, 0, f_cal=f, f_cyc=f, **kw)
    sqr[lab] = dict(mult=f, life_S=float(o["first_life"][0]), life_U=float(u["first_life"][0]),
                    gain=float(o["first_life"][0] / u["first_life"][0] - 1),
                    be_S=be_from_target(float(o["lcos"][0])), be_U=be_from_target(float(u["lcos"][0])))
print("square-root form:", sqr)
out["sqrt_form_cost"] = sqr

# ================================================================ (e) horizon and residual value
hz = []
for years in (8, 10, 15):
    lifesim.WEEKS_COST = years * 52
    for salv in (1.0, 0.0):
        row = dict(horizon_y=years, residual="prorated" if salv else "none")
        for cl, ckw in (CASES[0], CASES[1], CASES[3], CASES[6]):
            row[f"be_{cl}"] = be_det(dict(salvage=salv, **ckw), dict(salvage=salv))
        hz.append(row)
lifesim.WEEKS_COST = 10 * 52
print(pd.DataFrame(hz).round(1).to_string(index=False))
out["horizon_residual"] = hz

save_json(out, "review7.json")
