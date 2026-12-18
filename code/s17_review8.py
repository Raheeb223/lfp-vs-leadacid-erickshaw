"""Step 17: analyses for the eighth review (Journal of Energy Storage pre-submission review).

(a) Duty cycle: quantitative comparison of the measured and synthetic battery-power distributions
    (quantiles, two-sample Kolmogorov-Smirnov distance, share of energy delivered above given power levels).
(b) Daily energy: the spread of daily energy implied by the sampled specific energy and distance
    (same Monte Carlo draws as steps 11 and 15) and its effect on the break-even life.
(c) Pack-level resistance: round-trip efficiency and temperature rise of the pack when the cell-scaled resistances are
    multiplied by 1.5, 2 and 3 (interconnects, contactors, cell spread, ageing), and the break-even flooded-set life
    against survey-anchored and 280 Ah-type LFP with the efficiency and thermal rise of each case.
(d) Circuit-model errors on the held-out CALCE profiles, including maximum errors and the full SOC range.

Outputs: results/review8.json
"""
import os, sys
import numpy as np, pandas as pd
from common import save_json, load_json, RES, SEED, PROC, ROOT
import packsim
from packsim import simulate_day
from lifesim import sim_lfp, sim_la, BASE, E_LFP_STD, E_LA_STD
from scipy.stats import norm

# ---- helpers copied from step 15 (same Monte Carlo seed, order and break-even search)
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
RANGES = load_json("uncertainty.json")["ranges"]; names = list(RANGES)
lo = np.array([v[0] for v in RANGES.values()]); hi = np.array([v[1] for v in RANGES.values()])
F_SURVEY = 1.76
M_BATH = load_json("bath280_validation.json")["multiplier_end"]
NF = np.geomspace(25, 40000, 1500)
N = 4000
rng = np.random.default_rng(SEED)
U = norm.cdf(rng.standard_normal((N, len(names))))
idx = rng.integers(0, len(boot), N)
X = lo + (hi - lo) * U
d = {k: X[:, i] for i, k in enumerate(names)}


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


def be_mc(lfp_kw, E_lfp=E_LFP_STD, E_la=E_LA_STD, scale_demand=True, strategy=1):
    E_day = d["wh_km"] * d["km_day"] / 1000; s = E_day / BASE["E_day"] if scale_demand else 1.0
    cm = dict(E_day=E_day, km_day=d["km_day"], dT_amb=d["dT_amb"], tariff=d["tariff"], r=d["r"])
    lfp = sim_lfp(E_lfp * s, 0.9, strategy, p_cal=boot[idx, :5], p_cyc=boot[idx, 5:], price_lfp=d["price_lfp"],
                  charger_lfp=d["charger_lfp"], **cm, **lfp_kw)
    tgt = lfp["lcos"]
    la_kw = dict(price_la=d["price_la"], k_la=d["k_la"], T2_la=d["T2_la"], eta_la=d["eta_la"], scrap_la=d["scrap_la"], **cm)
    a = np.full(N, np.log(20.0)); b = np.full(N, np.log(60000.0))
    for _ in range(28):
        m = 0.5 * (a + b)
        ok = sim_la(E_la * s, n=N, N100=np.exp(m), **la_kw)["lcos"] <= tgt
        b = np.where(ok, m, b); a = np.where(ok, a, m)
    la = sim_la(E_la * s, n=N, N100=np.exp(b), **la_kw)
    life = np.where(la["first_life"] >= 15, np.nan, la["first_life"])
    return 12 * life, lfp["first_life"]

sys.stdout.reconfigure(encoding="utf-8")
out = {}
V_SYS, I_OFF = 48.0, 0.85

# ---------------------------------------------------------------- (a) measured vs synthetic power distribution
I = pd.read_csv(os.path.join(ROOT, "data", "own_rickshaw", "normal_operation_current_1hz.csv")).current_A.values
Pm = V_SYS * I
Ps = pd.read_csv(os.path.join(PROC, "rickshaw_cycle_1h.csv")).P_batt_W.values
Ps = np.clip(Ps, 0, None)                     # no regenerative braking in the synthetic cycle


def ks(a, b):
    g = np.sort(np.r_[a, b])
    Fa = np.searchsorted(np.sort(a), g, side="right") / a.size
    Fb = np.searchsorted(np.sort(b), g, side="right") / b.size
    return float(np.max(np.abs(Fa - Fb)))


def e_share_above(P, thr):
    return float(P[P > thr].sum() / P.sum())


qs = [10, 25, 50, 75, 90, 95, 99]
thr = V_SYS * I_OFF
mov_m, mov_s = Pm[Pm > thr], Ps[Ps > thr]
dist = dict(
    quantiles_pct=qs,
    measured_W=[float(np.percentile(Pm, q)) for q in qs],
    synthetic_W=[float(np.percentile(Ps, q)) for q in qs],
    moving_measured_W=[float(np.percentile(mov_m, q)) for q in qs],
    moving_synthetic_W=[float(np.percentile(mov_s, q)) for q in qs],
    mean_measured_W=float(Pm.mean()), mean_synthetic_W=float(Ps.mean()),
    rms_measured_W=float(np.sqrt((Pm ** 2).mean())), rms_synthetic_W=float(np.sqrt((Ps ** 2).mean())),
    cv_measured=float(Pm.std() / Pm.mean()), cv_synthetic=float(Ps.std() / Ps.mean()),
    frac_off_measured=float(np.mean(Pm <= thr)), frac_off_synthetic=float(np.mean(Ps <= thr)),
    ks_all=ks(Pm, Ps), ks_moving=ks(mov_m, mov_s),
    ks_moving_mean_normalised=ks(mov_m / mov_m.mean(), mov_s / mov_s.mean()),
    energy_share_above_1kW_measured=e_share_above(Pm, 1000.0), energy_share_above_1kW_synthetic=e_share_above(Ps, 1000.0),
    energy_share_above_1p5kW_measured=e_share_above(Pm, 1500.0), energy_share_above_1p5kW_synthetic=e_share_above(Ps, 1500.0),
    n_measured=int(Pm.size), n_synthetic=int(Ps.size),
    note="KS distance between empirical CDFs at 1 s resolution; samples are autocorrelated, so no p-value is reported.",
)
# C-rates of a 5.12 kWh pack under each trace (mean of moving periods and 95th percentile)
E_wh = E_LFP_STD * 1000
dist.update(c_p95_measured=float(np.percentile(Pm, 95) / E_wh), c_p95_synthetic=float(np.percentile(Ps, 95) / E_wh),
            c_mean_measured=float(Pm.mean() / E_wh), c_mean_synthetic=float(Ps.mean() / E_wh))
out["duty_distribution"] = dist
print("duty", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in dist.items() if not isinstance(v, list)})

# ---------------------------------------------------------------- (b) daily energy spread and break-even
E_day = d["wh_km"] * d["km_day"] / 1000
be_svy, _ = be_mc(dict(f_cal=F_SURVEY, f_cyc=F_SURVEY))
be_svy_fixed, _ = be_mc(dict(f_cal=F_SURVEY, f_cyc=F_SURVEY), scale_demand=False)
q = np.quantile(E_day, [0, 1 / 3, 2 / 3, 1])
terc = []
for i in range(3):
    m = (E_day >= q[i]) & (E_day <= q[i + 1])
    terc.append(dict(E_day_lo=float(q[i]), E_day_hi=float(q[i + 1]), be_scaled=summ(be_svy[m]),
                     be_fixed_packs=summ(be_svy_fixed[m])))
ok = np.isfinite(be_svy)
out["daily_energy"] = dict(
    E_day_kWh=summ(E_day), wh_km_range=[float(d["wh_km"].min()), float(d["wh_km"].max())],
    km_day_range=[float(d["km_day"].min()), float(d["km_day"].max())],
    spearman_Eday_vs_be_scaled=float(pd.Series(E_day[ok]).corr(pd.Series(be_svy[ok]), method="spearman")),
    be_survey_scaled=summ(be_svy), be_survey_fixed_packs=summ(be_svy_fixed), by_tercile=terc,
    note="scaled: both packs sized in proportion to the sampled daily energy (base rule); fixed: 5.12 kWh LFP and 6.0 kWh lead-acid regardless of demand")
print("daily energy", out["daily_energy"]["E_day_kWh"], terc)

# ---------------------------------------------------------------- (c) pack-level resistance
Pday = np.tile(np.clip(pd.read_csv(os.path.join(PROC, "rickshaw_cycle_1h.csv")).P_batt_W.values, 0, None), 8)
R0Q0, R1Q0 = packsim.R0Q, packsim.R1Q
rows = []
base = None
for f in (1.0, 1.5, 2.0, 3.0):
    packsim.R0Q, packsim.R1Q = R0Q0 * f, R1Q0 * f
    r = simulate_day(Pday, E_LFP_STD)
    if f == 1.0:
        base = r
    eta_rt = r["eta_rt"] * 0.975 / base["eta_rt"]            # anchored to the base-model value
    eta_dis = 0.985 * np.sqrt(eta_rt / 0.975)
    dTf = r["dT_max"] / base["dT_max"]
    kw = dict(eta_rt_lfp=eta_rt, eta_dis_lfp=eta_dis, dTop_f=dTf)
    svy = dict(f_cal=F_SURVEY, f_cyc=F_SURVEY, **kw)
    bath = dict(f_cal=M_BATH, f_cyc=M_BATH, **kw)
    o = sim_lfp(E_LFP_STD, 0.9, 1, **svy)
    rows.append(dict(R_factor=f, eta_rt_ecm=float(r["eta_rt"]), eta_rt_model=float(eta_rt), dT_max_K=float(r["dT_max"]),
                     life_survey_y=float(o["first_life"][0]), lcos_survey=float(o["lcos"][0]),
                     be_survey_mo=be_det(svy), be_bath_mo=be_det(bath)))
packsim.R0Q, packsim.R1Q = R0Q0, R1Q0
out["pack_resistance"] = rows
print(pd.DataFrame(rows).round(3))

# ---------------------------------------------------------------- (d) circuit-model errors (from step 4)
ecm = load_json("ecm_fit.json")["results"]
out["ecm_errors"] = {k: {m: float(v[m]) for m in v if m.startswith(("rmse", "max"))} for k, v in ecm.items()}

save_json(out, "review8.json")
print("saved review8.json")

# ---------------------------------------------------------------- (e) field-reported LFP service lives (Delhi survey 2-4 y; 3-y seller warranty)
svc = []
for L in (2.0, 3.0, 4.0):
    be, life = be_mc(dict(life_cap=L))
    svc.append(dict(service_life_y=L, be_mc=summ(be), be_det=be_det(dict(life_cap=L)), lfp_life_mc=summ(life)))
out["field_service_lives"] = svc
print(pd.DataFrame([{**{"L": r["service_life_y"], "det": r["be_det"]}, **r["be_mc"]} for r in svc]).round(1))

# ---------------------------------------------------------------- (f) larger lead-acid banks (60 V 140-150 Ah, 8.4-9.0 kWh) at the same demand
big = []
for E_la in (6.0, 8.4, 9.0):
    for lab, kw in (("survey", dict(f_cal=F_SURVEY, f_cyc=F_SURVEY)), ("service 3 y", dict(life_cap=3.0))):
        be = be_det(kw, E_la=E_la)
        big.append(dict(E_la=E_la, lfp=lab, be_det_mo=be, be_mc=summ(be_mc(kw, E_la=E_la)[0])))
out["large_leadacid_banks"] = big
print(pd.DataFrame([{**{k: v for k, v in r.items() if k != "be_mc"}, **r["be_mc"]} for r in big]).round(1))
save_json(out, "review8.json")
