"""Step 6c: what the new lead-acid evidence does to the cost comparison.

Two sources, neither used to fit the base model:
  (1) MIT laboratory cycling of 10 Ah sealed lead-acid batteries (s05c): equivalent N100 at 25 degC, a 25->45 degC
      acceleration of 1.5-3.2 (doubling interval T2 = 12-34 K, median 25 K, against the base 10 K), round-trip
      energy efficiency 0.79-0.89.
  (2) Lifetimes reported in Bangladesh (bdnews24.com, 28 Nov 2026, citing sellers, garages and a 2026 Pure Earth
      report): 8-12 months for 'powder' sets, 12-18 months for flooded 'water' sets, sellers up to 24 months;
      Pure Earth: five batteries per vehicle. These are reports, not measurements.

Deterministic part: the N100 that reproduces 8/12/18/24-month lives for 4.8, 6.0 and 7.2 kWh packs, with and without
the temperature acceleration; and LCOS for single changes. Probabilistic part: the s06b Monte Carlo (same seed,
N = 4000, independent sampling) rerun with the lead-acid inputs replaced as stated per case.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from common import save_json, load_json, RES, SEED
from lifesim import sim_lfp, sim_la, BASE

sys.stdout.reconfigure(encoding="utf-8")
mit = load_json("mit_sla_validation.json")
sc = {s["scenario"].split()[0]: s for s in load_json("scenarios.json")["scenarios"]}
T2_MIT = mit["T2_implied_median"]                     # doubling interval implied by the MIT 25/45 degC tests
T2_LO, T2_HI = mit["T2_implied_range"]

# ---------------------------------------------------------------- implied N100 from reported lives
Ns = np.arange(100, 3001, 10.0)
implied = []
for E in (4.8, 6.0, 7.2):
    for T2, lab in ((10.0, "x2 per 10 K (base)"), (T2_MIT, "T2 = %.0f K (MIT median)" % T2_MIT)):
        L = sim_la(np.full(Ns.size, E), N100=Ns, T2_la=T2)["first_life"]
        row = dict(E_kWh=E, temp_accel=lab)
        for m in (8, 12, 18, 24):
            i = np.argmax(L >= m / 12)
            row[f"N100_{m}mo"] = int(Ns[i]) if L[i] >= m / 12 else None
        row["life_at_400_mo"] = float(12 * sim_la(E, N100=400, T2_la=T2)["first_life"][0])
        implied.append(row)
implied = pd.DataFrame(implied)
pd.set_option("display.width", 220); print(implied.to_string(index=False))

# ---------------------------------------------------------------- deterministic one-at-a-time LCOS (Tk/kWh)
lfp_nom, lfp_field = sc["S2"]["lcos"], sc["S2-f"]["lcos"]
det = []
for name, kw in [("Base model", {}),
                 ("Efficiency 0.876 (MIT median)", dict(eta_la=mit["eta_Wh_median"])),
                 ("T2 = %.0f K (MIT median)" % T2_MIT, dict(T2_la=T2_MIT)),
                 ("N100 = 136 (best MIT battery, 25 °C)", dict(N100=max(mit["N100_eq_all25_range"]))),
                 ("T2 MIT + eta 0.876 + N100 = 1020", dict(T2_la=T2_MIT, eta_la=mit["eta_Wh_median"], N100=1020)),
                 ("T2 MIT + eta 0.876 + N100 = 1820", dict(T2_la=T2_MIT, eta_la=mit["eta_Wh_median"], N100=1820))]:
    r = dict(case=name)
    for E in (4.8, 5.6):
        o = sim_la(E, **kw); r[f"lcos_{E}"] = float(o["lcos"][0]); r[f"life_mo_{E}"] = float(12 * o["first_life"][0])
    det.append(r)
det = pd.DataFrame(det); print(det.round(1).to_string(index=False))

# ---------------------------------------------------------------- Monte Carlo cases
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
RANGES = load_json("uncertainty.json")["ranges"]; names = list(RANGES)
lo = np.array([v[0] for v in RANGES.values()]); hi = np.array([v[1] for v in RANGES.values()])
N = 4000


def sample():
    rng = np.random.default_rng(SEED)
    U = norm.cdf(rng.standard_normal((N, len(names))))
    idx = rng.integers(0, len(boot), N)
    return lo + (hi - lo) * U, idx, U


def run(X, idx, la_over):
    d = {k: X[:, i] for i, k in enumerate(names)}
    d.update(la_over)
    E_day = d["wh_km"] * d["km_day"] / 1000; scale = E_day / BASE["E_day"]
    common = dict(E_day=E_day, km_day=d["km_day"], dT_amb=d["dT_amb"], tariff=d["tariff"], r=d["r"])
    lfp = sim_lfp(5.12 * scale, 0.9, 1, p_cal=boot[idx, :5], p_cyc=boot[idx, 5:], f_cal=d["cell_mult"], f_cyc=d["cell_mult"],
                  price_lfp=d["price_lfp"], charger_lfp=d["charger_lfp"], **common)
    la = sim_la(4.8 * scale, price_la=d["price_la"], N100=d["N100"], k_la=d["k_la"], T2_la=d["T2_la"], eta_la=d["eta_la"],
                scrap_la=d["scrap_la"], **common)
    return lfp, la


X, idx, U = sample()
uN, uE = U[:, names.index("N100")], U[:, names.index("eta_la")]
e_lo, e_hi = mit["eta_Wh_range"]
T2s = T2_LO + (T2_HI - T2_LO) * U[:, names.index("T2_la")]
# life anchored to the Bangladeshi reports: target life uniform 8-24 months for the 4.8 kWh set, converted to N100 with
# the MIT-T2 map; T2 and efficiency sampled over the MIT ranges
m_rep = implied[(implied.E_kWh == 4.8) & (implied.temp_accel.str.startswith("T2"))].iloc[0]
months_tab = np.array([8, 12, 18, 24]); n100_tab = np.array([m_rep[f"N100_{m}mo"] for m in months_tab], float)
n100_18 = np.interp(8 + 10 * uN, months_tab, n100_tab)      # 8-18 months: powder and flooded sets as reported
n100_24 = np.interp(8 + 16 * uN, months_tab, n100_tab)      # 8-24 months: including sellers' claims
eta_s = e_lo + (e_hi - e_lo) * uE
mult_field = 1.76 + 0.74 * U[:, names.index("cell_mult")]
cases = [("Base ranges (independent)", {}),
         ("T2 from MIT (12-34 K)", dict(T2_la=T2s)),
         ("T2 and efficiency from MIT", dict(T2_la=T2s, eta_la=eta_s)),
         ("As above, life 8-18 months (reports)", dict(T2_la=T2s, eta_la=eta_s, N100=n100_18)),
         ("As above, life 8-24 months (incl. sellers)", dict(T2_la=T2s, eta_la=eta_s, N100=n100_24)),
         ("Life 8-18 months, LFP fade x1.76-2.5", dict(T2_la=T2s, eta_la=eta_s, N100=n100_18, cell_mult=mult_field)),
         ("Life 8-24 months, LFP fade x1.76-2.5", dict(T2_la=T2s, eta_la=eta_s, N100=n100_24, cell_mult=mult_field))]
mc = []
for name, over in cases:
    lfp, la = run(X, idx, over)
    mc.append(dict(case=name, p_lfp_cheaper=float(np.mean(lfp["lcos"] < la["lcos"])),
                   lcos_lfp_median=float(np.median(lfp["lcos"])), lcos_la_median=float(np.median(la["lcos"])),
                   life_la_median_mo=float(12 * np.median(la["first_life"])),
                   life_lfp_median_y=float(np.median(lfp["first_life"]))))
mc = pd.DataFrame(mc); print(mc.round(3).to_string(index=False))

# ---------------------------------------------------------------- break-even lead-acid life (months)
# the lead-acid set life at which lead-acid LCOS equals LFP LCOS (base inputs otherwise)
# LFP: S2 design (5.12 kWh, uncontrolled charging) with the fade multipliers measured or assumed in the paper
be = []
Nf = np.arange(100, 8001, 10.0)
bath_m = load_json("bath280_validation.json")["multiplier_end"]
for mult, tl in ((1.0, "nominal"), (bath_m, "280 Ah cell"), (1.61, "Sadil cells"), (1.76, "field-anchored"), (2.5, "poor")):
    f = sim_lfp(5.12, 0.9, 0, f_cal=mult, f_cyc=mult)
    tgt = float(f["lcos"][0])
    for E in (4.8, 5.6):
        for T2, lab in ((10.0, "base"), (T2_MIT, "T2 MIT, eta 0.876")):
            kw = dict(T2_la=T2) if T2 == 10.0 else dict(T2_la=T2, eta_la=mit["eta_Wh_median"])
            o = sim_la(np.full(Nf.size, E), N100=Nf, **kw)
            i = int(np.argmax(o["lcos"] <= tgt))
            be.append(dict(mult=mult, lfp_case=tl, lfp_life_y=float(f["first_life"][0]), lcos_lfp=tgt, E_la=E, la_case=lab,
                           N100_be=float(Nf[i]), life_be_mo=float(12 * o["first_life"][i])))
be = pd.DataFrame(be); print(be.round(1).to_string(index=False))
save_json(dict(implied_N100=implied.to_dict("records"), deterministic=det.to_dict("records"), monte_carlo=mc.to_dict("records"),
               breakeven_life=be.to_dict("records"), reported_life_months=[8, 24], T2_MIT=T2_MIT, T2_range=[T2_LO, T2_HI],
               lcos_lfp_nominal=lfp_nom, lcos_lfp_field=lfp_field, N=N), "leadacid_evidence.json")
