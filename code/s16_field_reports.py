"""Step 16: published field reports used as external checks (no refitting of any model).

(a) Gautam (2020), MSc thesis, Tribhuvan University: same-route comparison of two Kathmandu "safa tempo" electric
    three-wheelers, one with a Sinopoly LiFePO4 pack (300 Ah, 76.8 V; NPR 900,000) and one with Trojan T-125
    deep-cycle lead-acid sets (12 x 6 V, 240 Ah, 72 V; NPR 300,000 per set; two sets swapped daily). Reported:
    lead-acid sets "now last barely 12 months (formerly 18 months)"; the two lead-acid sets of the studied vehicle
    are tabulated over a 19-month life; LFP packs in service since January 2017. The 72-month LFP life in the
    thesis is an assumption (capacity fade was not measured; the thesis recommends that it be studied).
    Used here only for the per-kWh price ratio and the reported lead-acid lives.
(b) Pure Earth / SMEP (2026) factsheet: a set of EZ-bike batteries "cost over 72,000 Tk" and "lasts only 8-11
    months"; its annex describes a typical 60 V, 140 Ah set (8.4 kWh). Method of the life figure not stated, and the
    same annex assumes recycling once in 1.5 years for its market estimate. The break-even LFP life for this set
    is computed with the cost model at the implied price per kWh (a lower bound, since the price is "over").
(c) Ramirez-Meyers et al. (2023), J. Energy Storage 59, 106472: 192 statistically sampled LiFePO4 26650 cells from a
    hybrid-bus pack retired after about 10 years (Toronto); fitted Weibull of percent initial capacity
    (lambda = 0.6008, k = 6.741). Quantiles are computed here to state the cell-to-cell spread of a field-aged pack.
"""
import os, sys
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm
from common import save_json, load_json, RES, SEED
from lifesim import sim_lfp, sim_la, BASE, E_LFP_STD, E_LA_STD

sys.stdout.reconfigure(encoding="utf-8")
out = {}

# ---------------------------------------------------------------- (a) Nepal thesis
E_LFP_NP = 300 * 76.8 / 1000; E_LA_NP = 240 * 72 / 1000
P_LFP_NP, P_LA_NP = 900000.0, 300000.0
out["gautam2020"] = dict(
    E_lfp_kWh=E_LFP_NP, E_la_set_kWh=E_LA_NP, price_lfp_npr=P_LFP_NP, price_la_set_npr=P_LA_NP,
    price_lfp_per_kWh=P_LFP_NP / E_LFP_NP, price_la_per_kWh=P_LA_NP / E_LA_NP,
    price_ratio_per_kWh=(P_LFP_NP / E_LFP_NP) / (P_LA_NP / E_LA_NP),
    paper_price_ratio_per_kWh=BASE["price_lfp"] / BASE["price_la"],
    la_life_reported_mo=[12, 18], la_two_set_life_mo=19, lfp_in_service_since="2017-01", thesis_date="2020-01",
    lfp_max_service_at_thesis_mo=36, lfp_life_assumed_mo=72)
print("Nepal:", out["gautam2020"])

# ---------------------------------------------------------------- (b) Pure Earth set: break-even LFP life
SET_PE_KWH = 60 * 140 / 1000
PK_PE = 72000.0 / SET_PE_KWH
out["pureearth"] = dict(price_set_tk=72000.0, set_kWh=SET_PE_KWH, price_per_kWh=PK_PE, life_mo=[8, 11],
                        price_per_kWh_vs_base=PK_PE / BASE["price_la"])

NF = np.geomspace(25, 40000, 1500)


def be_det(lfp_kw, pk):
    tgt = sim_lfp(E_LFP_STD, 0.9, 1, **lfp_kw)["lcos"][0]
    o = sim_la(np.full(NF.size, E_LA_STD), N100=NF, price_la=pk)
    ok = o["lcos"] <= tgt
    i = int(np.argmax(ok))
    return float(12 * o["first_life"][i]) if ok.any() and o["first_life"][i] < 15 else float("nan")


def need(m, pk):
    Ls = np.array([0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12])
    B = np.array([be_det(dict(life_cap=L), pk) for L in Ls]); ok = np.isfinite(B)
    if ok.sum() < 2 or m < B[ok].min():
        return float("nan")
    j = int(np.searchsorted(B[ok], m)); a, b = Ls[ok][max(j - 1, 0)], Ls[ok][min(j, ok.sum() - 1)]
    return float(a) if a == b else float(brentq(lambda L: be_det(dict(life_cap=L), pk) - m, a, b, xtol=1e-3))


out["pureearth"]["lfp_life_needed_det_y"] = {str(m): need(m, PK_PE) for m in (8, 11)}

# Monte Carlo ratio for an imposed 3-year LFP life, lead-acid price fixed at the implied value (same draws as step 15)
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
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
lfp = sim_lfp(E_LFP_STD * s, 0.9, 1, p_cal=boot[idx, :5], p_cyc=boot[idx, 5:], price_lfp=d["price_lfp"],
              charger_lfp=d["charger_lfp"], life_cap=3.0, **cm)
la_kw = dict(price_la=np.full(N, PK_PE), k_la=d["k_la"], T2_la=d["T2_la"], eta_la=d["eta_la"], scrap_la=d["scrap_la"], **cm)
a = np.full(N, np.log(20.0)); b = np.full(N, np.log(60000.0))
for _ in range(28):
    m = 0.5 * (a + b)
    ok = sim_la(E_LA_STD * s, n=N, N100=np.exp(m), **la_kw)["lcos"] <= lfp["lcos"]
    b = np.where(ok, m, b); a = np.where(ok, a, m)
la = sim_la(E_LA_STD * s, n=N, N100=np.exp(b), **la_kw)
be = 12 * np.where(la["first_life"] >= 15, np.nan, la["first_life"])
r = 36.0 / be; r = r[np.isfinite(r)]
med = float(np.median(r))
out["pureearth"]["ratio_mc_L3"] = dict(median=med, lo95=float(np.percentile(r, 2.5)), hi95=float(np.percentile(r, 97.5)))
out["pureearth"]["lfp_life_needed_mc_y"] = {str(m): med * m / 12 for m in (8, 11)}
print("Pure Earth:", out["pureearth"])

# ---------------------------------------------------------------- (c) field-aged LFP hybrid-bus pack
lam, k = 0.6008, 6.741
q = lambda p: lam * (-np.log(1 - p)) ** (1 / k)
out["ramirezmeyers2023"] = dict(weibull_lambda=lam, weibull_k=k, service_years=10, n_cells=192,
                                pic_p10=float(q(0.10)), pic_median=float(q(0.5)), pic_p90=float(q(0.90)),
                                share_below_80=float(1 - np.exp(-(0.8 / lam) ** k)))
print("Ramirez-Meyers:", out["ramirezmeyers2023"])
save_json(out, "field_reports.json")
