"""Step 6c: what the lead-acid evidence does to the cost comparison.

Two sources, neither used to fit the cycle-life parameter N100:
  (1) MIT laboratory cycling of 10 Ah sealed lead-acid batteries (s05c): a 25->45 degC acceleration of 1.5-3.2
      (doubling interval T2 = 12-34 K, median 25 K; used as the base T2 and its sampled range), round-trip energy
      efficiency 0.79-0.89.
  (2) Lifetimes reported in Bangladesh (bdnews24.com, 28 Nov 2026, citing sellers, garages and a 2026 Pure Earth
      report): 8-12 months for 'powder' sets, 12-18 months for flooded 'water' sets, sellers up to 24 months; five
      batteries per vehicle (6.0 kWh). These are reports, not measurements.

Deterministic part: the N100 that reproduces 8/12/18/24-month lives for 4.8, 6.0 and 7.2 kWh sets; LCOS for single
changes; and the break-even set life (the lead-acid set life at which lead-acid and LFP have the same LCOS).
Probabilistic part: the s06b Monte Carlo (same seed, N = 4000, independent sampling) rerun with the lead-acid life
anchored, sample by sample, to a set life drawn from the reported range (the five-battery set, scaled with the
sampled daily demand, at the sample's own temperature and T2), and with several representations of LFP field quality.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from common import save_json, load_json, RES, SEED
from lifesim import sim_lfp, sim_la, n100_for_life, BASE, E_LFP_STD, E_LA_STD

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)
mit = load_json("mit_sla_validation.json")
scj = load_json("scenarios.json")
E_LA_OPT, LIFE_CAP = scj["E_la_opt"], scj["life_cap_y"]
ETA_MIT = mit["eta_Wh_median"]

# ---------------------------------------------------------------- implied N100 from reported lives
Ns = np.arange(50, 4001, 10.0)
implied = []
for E in (4.8, 6.0, 7.2):
    for T2, lab in ((BASE["T2_la"], "T2 = 25 K (base, MIT median)"), (10.0, "T2 = 10 K (rule of thumb)")):
        L = sim_la(np.full(Ns.size, E), N100=Ns, T2_la=T2)["first_life"]
        row = dict(E_kWh=E, temp_accel=lab)
        for m in (8, 12, 18, 24):
            i = np.argmax(L >= m / 12)
            row[f"N100_{m}mo"] = int(Ns[i]) if L[i] >= m / 12 else None
        row["life_at_400_mo"] = float(12 * sim_la(E, N100=400, T2_la=T2)["first_life"][0])
        implied.append(row)
implied = pd.DataFrame(implied); print(implied.to_string(index=False))

# ---------------------------------------------------------------- deterministic one-at-a-time LCOS (Tk/kWh)
det = []
for name, kw in [("Base model", {}),
                 ("Efficiency 0.876 (MIT median)", dict(eta_la=ETA_MIT)),
                 ("T2 = 10 K (rule of thumb)", dict(T2_la=10.0)),
                 ("N100 = 136 (best MIT battery, 25 degC)", dict(N100=max(mit["N100_eq_all25_range"]))),
                 ("No rate/efficiency derating", dict(u_la=1.0, eta_dis_la=1.0)),
                 ("Derating 0.90 only (same 10 % reserve as LFP)", dict(u_la=0.90, eta_dis_la=1.0))]:
    r = dict(case=name)
    for E in (4.8, E_LA_STD, E_LA_OPT):
        o = sim_la(E, **kw); r[f"lcos_{E}"] = float(o["lcos"][0]); r[f"life_mo_{E}"] = float(12 * o["first_life"][0])
    det.append(r)
det = pd.DataFrame(det); print(det.round(1).to_string(index=False))

# ---------------------------------------------------------------- break-even set life (deterministic, base inputs)
# LFP 5.12 kWh pack, uncontrolled and scheduled charging, with the fade multipliers measured or assumed in the paper,
# and with the non-fade service-life reading of the field anchor; lead-acid set of 6.0 kWh (reported) or the
# cost-optimal size, with the base or the MIT-median efficiency.
be = []
Nf = np.geomspace(30, 30000, 1200)
bath_m = load_json("bath280_validation.json")["multiplier_end"]
lfp_cases = [(1.0, "nominal", {}), (bath_m, "280 Ah cell", {}), (1.61, "Sadil cells", {}), (1.76, "field-anchored", {}),
             (2.5, "poor", {}), (1.0, "nominal fade, 43.5-month service life", dict(life_cap=LIFE_CAP))]
la_curves = {}
for E in (E_LA_STD, E_LA_OPT):
    for lab, kw in (("eta 0.78 (base)", {}), ("eta 0.876 (MIT)", dict(eta_la=ETA_MIT))):
        la_curves[(E, lab)] = sim_la(np.full(Nf.size, E), N100=Nf, **kw)
for mult, tl, extra in lfp_cases:
    for s, sl in ((0, "uncontrolled"), (1, "scheduled")):
        f = sim_lfp(E_LFP_STD, 0.9, s, f_cal=mult, f_cyc=mult, **extra)
        tgt = float(f["lcos"][0])
        for (E, lab), o in la_curves.items():
            i = int(np.argmax(o["lcos"] <= tgt))
            be.append(dict(mult=mult, lfp_case=tl, strategy=sl, lfp_life_y=float(f["first_life"][0]), lcos_lfp=tgt, E_la=E,
                           la_case=lab, N100_be=float(Nf[i]), life_be_mo=float(12 * o["first_life"][i])))
be = pd.DataFrame(be); print(be.round(2).to_string(index=False))
# the same deterministic break-even at the high discount rates of informal credit (nominal and survey-anchored cells)
be_r = []
for rr in (0.25, 0.40):
    curves_r = {(E, lab): sim_la(np.full(Nf.size, E), N100=Nf, r=rr, **kw)
                for E in (E_LA_STD, E_LA_OPT) for lab, kw in (("eta 0.78 (base)", {}), ("eta 0.876 (MIT)", dict(eta_la=ETA_MIT)))}
    for mult, tl in ((1.0, "nominal"), (1.76, "field-anchored")):
        for s, sl in ((0, "uncontrolled"), (1, "scheduled")):
            f = sim_lfp(E_LFP_STD, 0.9, s, f_cal=mult, f_cyc=mult, r=rr)
            tgt = float(f["lcos"][0])
            for (E, lab), o in curves_r.items():
                i = int(np.argmax(o["lcos"] <= tgt))
                be_r.append(dict(r=rr, mult=mult, lfp_case=tl, strategy=sl, lfp_life_y=float(f["first_life"][0]), lcos_lfp=tgt, E_la=E,
                                 la_case=lab, life_be_mo=float(12 * o["first_life"][i]) if (o["lcos"] <= tgt).any() else float("nan")))
be_r = pd.DataFrame(be_r); print(be_r.round(2).to_string(index=False))

# ---------------------------------------------------------------- Monte Carlo cases
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
RANGES = load_json("uncertainty.json")["ranges"]; names = list(RANGES)
lo = np.array([v[0] for v in RANGES.values()]); hi = np.array([v[1] for v in RANGES.values()])
N = 4000
rng = np.random.default_rng(SEED)
U = norm.cdf(rng.standard_normal((N, len(names))))
idx = rng.integers(0, len(boot), N)
X = lo + (hi - lo) * U
col = lambda k: U[:, names.index(k)]
d0 = {k: X[:, i] for i, k in enumerate(names)}
E_day = d0["wh_km"] * d0["km_day"] / 1000; scale = E_day / BASE["E_day"]
cm = dict(E_day=E_day, km_day=d0["km_day"], dT_amb=d0["dT_amb"], tariff=d0["tariff"], r=d0["r"])


def anchored_n100(months_lo, months_hi):
    """N100 per sample that gives the sampled set its target life (uniform in the reported range)."""
    target = (months_lo + (months_hi - months_lo) * col("N100")) / 12
    return n100_for_life(target, E_LA_STD * scale, E_day=E_day, dT_amb=d0["dT_amb"], T2_la=d0["T2_la"], k_la=d0["k_la"]), target


n100_18, tgt18 = anchored_n100(8, 18)
n100_24, tgt24 = anchored_n100(8, 24)
eta_mit = mit["eta_Wh_range"][0] + (mit["eta_Wh_range"][1] - mit["eta_Wh_range"][0]) * col("eta_la")
mult_field = 1.76 + 0.74 * col("cell_mult")


def run(over, lfp_extra=None):
    d = dict(d0); d.update(over)
    lfp = sim_lfp(E_LFP_STD * scale, 0.9, 1, p_cal=boot[idx, :5], p_cyc=boot[idx, 5:], f_cal=d["cell_mult"], f_cyc=d["cell_mult"],
                  price_lfp=d["price_lfp"], charger_lfp=d["charger_lfp"], **cm, **(lfp_extra or {}))
    lfp_u = sim_lfp(E_LFP_STD * scale, 0.9, 0, p_cal=boot[idx, :5], p_cyc=boot[idx, 5:], f_cal=d["cell_mult"], f_cyc=d["cell_mult"],
                    price_lfp=d["price_lfp"], charger_lfp=d["charger_lfp"], **cm, **(lfp_extra or {}))
    la = sim_la(E_LA_STD * scale, price_la=d["price_la"], N100=d["N100"], k_la=d["k_la"], T2_la=d["T2_la"], eta_la=d["eta_la"],
                scrap_la=d["scrap_la"], **cm)
    return lfp, lfp_u, la


ones = np.ones(N)
cases = [("Model-only: base ranges", {}, None),
         ("Model-only, MIT efficiency", dict(eta_la=eta_mit), None),
         ("Set life 8-18 months; LFP multiplier 1.0-2.5", dict(eta_la=eta_mit, N100=n100_18), None),
         ("Set life 8-24 months; LFP multiplier 1.0-2.5", dict(eta_la=eta_mit, N100=n100_24), None),
         ("Set life 8-18 months; LFP multiplier 1.76-2.5", dict(eta_la=eta_mit, N100=n100_18, cell_mult=mult_field), None),
         ("Set life 8-24 months; LFP multiplier 1.76-2.5", dict(eta_la=eta_mit, N100=n100_24, cell_mult=mult_field), None),
         ("Set life 8-18 months; LFP nominal fade + 43.5-month service life", dict(eta_la=eta_mit, N100=n100_18, cell_mult=ones), dict(life_cap=LIFE_CAP)),
         ("Set life 8-24 months; LFP nominal fade + 43.5-month service life", dict(eta_la=eta_mit, N100=n100_24, cell_mult=ones), dict(life_cap=LIFE_CAP))]
mc = []
for name, over, extra in cases:
    lfp, lfp_u, la = run(over, extra)
    mc.append(dict(case=name, p_lfp_cheaper=float(np.mean(lfp["lcos"] < la["lcos"])),
                   lcos_lfp_median=float(np.median(lfp["lcos"])), lcos_la_median=float(np.median(la["lcos"])),
                   life_la_median_mo=float(12 * np.median(la["first_life"])),
                   life_lfp_median_y=float(np.median(lfp["first_life"])),
                   lcos_gain_sched_median=float(np.median(1 - lfp["lcos"] / lfp_u["lcos"])),
                   life_gain_sched_median=float(np.median(lfp["first_life"] / lfp_u["first_life"] - 1))))
mc = pd.DataFrame(mc); print(mc.round(3).to_string(index=False))
anchor_err = dict(max_abs_err_months_18=float(12 * np.max(np.abs(run(dict(N100=n100_18))[2]["first_life"] - tgt18))),
                  max_abs_err_months_24=float(12 * np.max(np.abs(run(dict(N100=n100_24))[2]["first_life"] - tgt24))),
                  n100_18_range=[float(np.percentile(n100_18, 2.5)), float(np.percentile(n100_18, 97.5))],
                  n100_24_range=[float(np.percentile(n100_24, 2.5)), float(np.percentile(n100_24, 97.5))])
print(anchor_err)

save_json(dict(implied_N100=implied.to_dict("records"), deterministic=det.to_dict("records"), monte_carlo=mc.to_dict("records"),
               breakeven_life=be.to_dict("records"), breakeven_life_r=be_r.to_dict("records"), reported_life_months=[8, 24], T2_MIT=mit["T2_implied_median"],
               T2_range=mit["T2_implied_range"], E_la_std=E_LA_STD, E_la_opt=E_LA_OPT, anchor=anchor_err, N=N),
          "leadacid_evidence.json")
