"""Step 11 (revision 3): the break-even lead-acid set life as the primary result, and checks requested in review.

(a) Break-even set life under uncertainty. For each Monte Carlo sample of the economic and usage inputs (prices,
    tariff, discount rate, demand, temperature, lead-acid T2, k, efficiency, scrap credit, LFP charger cost) and for a
    fixed LFP cell quality, find the lead-acid N100 at which the lead-acid and LFP LCOS are equal, and report the life
    of the lead-acid set at that N100. This life does not depend on the sampled range of N100 or of the LFP
    multiplier, which are the two inputs that the share of samples depends on most.
(b) Sobol indices with lead-acid life parameterised by the reported set life (8-24 months) instead of N100.
(c) DoD-limit structural check: how large the DoD coefficient b1 would have to be before a DoD limit below 90 %
    becomes cost-optimal.
(d) Operating days: six instead of seven days per week.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze
from common import save_json, load_json, RES, SEED, savefig, plt, C
from lifesim import sim_lfp, sim_la, n100_for_life, BASE, E_LFP_STD, E_LA_STD, P_CYC0

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
RANGES = load_json("uncertainty.json")["ranges"]; names = list(RANGES)
lo = np.array([v[0] for v in RANGES.values()]); hi = np.array([v[1] for v in RANGES.values()])
scj = load_json("scenarios.json"); LIFE_CAP = scj["life_cap_y"]
bath_m = load_json("bath280_validation.json")["multiplier_end"]
out = {}


def summ(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return dict(median=float(np.median(a)), lo95=float(np.percentile(a, 2.5)), hi95=float(np.percentile(a, 97.5)))


def breakeven_life(d, idx, mult, lfp_extra=None, strategy=1, r_override=None):
    """Lead-acid set life (years) at which LA LCOS = LFP LCOS, per sample."""
    E_day = d["wh_km"] * d["km_day"] / 1000; s = E_day / BASE["E_day"]
    r = d["r"] if r_override is None else np.full(len(E_day), r_override)
    cm = dict(E_day=E_day, km_day=d["km_day"], dT_amb=d["dT_amb"], tariff=d["tariff"], r=r)
    n = len(E_day)
    lfp = sim_lfp(E_LFP_STD * s, 0.9, strategy, p_cal=boot[idx, :5], p_cyc=boot[idx, 5:], f_cal=mult, f_cyc=mult,
                  price_lfp=d["price_lfp"], charger_lfp=d["charger_lfp"], **cm, **(lfp_extra or {}))
    target = lfp["lcos"]
    la_kw = dict(price_la=d["price_la"], k_la=d["k_la"], T2_la=d["T2_la"], eta_la=d["eta_la"], scrap_la=d["scrap_la"], **cm)
    a = np.full(n, np.log(20.0)); b = np.full(n, np.log(60000.0))
    for _ in range(28):                      # LA LCOS decreases with N100: find the smallest N100 with LCOS <= target
        m = 0.5 * (a + b)
        ok = sim_la(E_LA_STD * s, n=n, N100=np.exp(m), **la_kw)["lcos"] <= target
        b = np.where(ok, m, b); a = np.where(ok, a, m)
    la = sim_la(E_LA_STD * s, n=n, N100=np.exp(b), **la_kw)
    life = np.where(la["first_life"] >= 15, np.nan, la["first_life"])   # beyond the 15-year life window: not resolved
    return life, lfp["first_life"], np.exp(b)


# ---------------------------------------------------------------- (a) break-even set life under uncertainty
N = 4000
rng = np.random.default_rng(SEED)
U = norm.cdf(rng.standard_normal((N, len(names))))
idx = rng.integers(0, len(boot), N)
X = lo + (hi - lo) * U
d = {k: X[:, i] for i, k in enumerate(names)}
cases = [("nominal (x1.00)", 1.0, None), (f"280 Ah cell (x{bath_m:.2f})", bath_m, None), ("Sadil cells (x1.61)", 1.61, None),
         ("field-anchored (x1.76)", 1.76, None), ("poor (x2.50)", 2.5, None),
         ("nominal fade, 43.5-month service life", 1.0, dict(life_cap=LIFE_CAP))]
be = []
be_samples = {}
for lab, m, extra in cases:
    for strat, sl in ((1, "scheduled"), (0, "uncontrolled")):
        life, lfp_life, n100 = breakeven_life(d, idx, np.full(N, m), extra, strategy=strat)
        row = dict(lfp_case=lab, mult=m, strategy=sl, life_be_mo=summ(12 * life), lfp_life_y=summ(lfp_life),
                   n100_be=summ(n100), share_unresolved=float(np.mean(~np.isfinite(life))))
        be.append(row)
        if strat == 1:
            be_samples[lab] = 12 * life
        print(lab, sl, {k: (round(v["median"], 1), round(v["lo95"], 1), round(v["hi95"], 1)) if isinstance(v, dict) else v for k, v in row.items() if k not in ("lfp_case",)})
# high discount rate (informal credit) for the field-anchored and nominal cases
for lab, m in (("nominal (x1.00)", 1.0), ("field-anchored (x1.76)", 1.76)):
    for rr in (0.25, 0.40):
        for strat, sl in ((1, "scheduled"), (0, "uncontrolled")):
            life, lfp_life, _ = breakeven_life(d, idx, np.full(N, m), None, strategy=strat, r_override=rr)
            be.append(dict(lfp_case=lab, mult=m, strategy=f"{sl}, r = {rr:.2f}", life_be_mo=summ(12 * life), lfp_life_y=summ(lfp_life),
                           share_unresolved=float(np.mean(~np.isfinite(life)))))
            print(lab, sl, rr, summ(12 * life), summ(lfp_life))
out["breakeven_life_mc"] = be

# ---------------------------------------------------------------- (b) Sobol with lead-acid life as reported set life
RANGES_F = dict(RANGES); RANGES_F.pop("N100"); RANGES_F["la_life_mo"] = (8.0, 24.0)
probF = dict(num_vars=len(RANGES_F), names=list(RANGES_F), bounds=[list(v) for v in RANGES_F.values()])
XS = sobol_sample.sample(probF, 1024, calc_second_order=False, seed=SEED)
dS = {k: XS[:, i] for i, k in enumerate(RANGES_F)}
E_day = dS["wh_km"] * dS["km_day"] / 1000; s = E_day / BASE["E_day"]
cm = dict(E_day=E_day, km_day=dS["km_day"], dT_amb=dS["dT_amb"], tariff=dS["tariff"], r=dS["r"])
n100 = n100_for_life(dS["la_life_mo"] / 12, E_LA_STD * s, E_day=E_day, dT_amb=dS["dT_amb"], T2_la=dS["T2_la"], k_la=dS["k_la"])
lfp = sim_lfp(E_LFP_STD * s, 0.9, 1, f_cal=dS["cell_mult"], f_cyc=dS["cell_mult"], price_lfp=dS["price_lfp"], charger_lfp=dS["charger_lfp"], **cm)
la = sim_la(E_LA_STD * s, N100=n100, price_la=dS["price_la"], k_la=dS["k_la"], T2_la=dS["T2_la"], eta_la=dS["eta_la"], scrap_la=dS["scrap_la"], **cm)
y = la["lcos"] - lfp["lcos"]; y = np.where(np.isfinite(y), y, np.nanmedian(y))
rS = sobol_analyze.analyze(probF, y, calc_second_order=False, seed=SEED)
sobF = pd.DataFrame(dict(S1=rS["S1"], S1_conf=rS["S1_conf"], ST=rS["ST"], ST_conf=rS["ST_conf"]), index=probF["names"])
print(sobF.round(3).sort_values("ST", ascending=False).to_string())
out["sobol_field_life"] = sobF.reset_index().to_dict("records"); out["n_sobol_field"] = len(XS)

# ---------------------------------------------------------------- (c) DoD limit: how strong a DoD penalty would matter
caps = np.array([0.5, 0.6, 0.7, 0.8, 0.9]); fac = np.array([0.9, 0.95, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0])
E_req = BASE["E_day"] / 0.985
G = [(c, f) for c in caps for f in fac]
b1s = np.round(np.arange(0.0, 6.01, 0.25), 2)
dod_thr = []
for mult in (1.0, 1.76):
    rows = []
    for b1 in b1s:
        py = P_CYC0.copy(); py[2] = b1
        cc = np.array([g[0] for g in G]); ff = np.array([g[1] for g in G])
        o = sim_lfp(E_req / (0.8 * cc) * ff, cc, 1, p_cyc=py, f_cal=mult, f_cyc=mult)
        L = np.where(np.isnan(o["lcos"]), np.inf, o["lcos"])
        k = int(np.argmin(L)); best90 = L[cc == 0.9].min()
        rows.append(dict(mult=mult, b1=b1, cap_opt=float(cc[k]), gain_vs_90=float(1 - L[k] / best90)))
    df = pd.DataFrame(rows); print(df.to_string(index=False))
    first = df[df.cap_opt < 0.9]
    dod_thr.append(dict(mult=mult, b1_threshold=float(first.b1.min()) if len(first) else None,
                        b1_boot_hi95=float(np.percentile(boot[:, 7], 97.5)), b1_boot_max=float(boot[:, 7].max()),
                        table=df.to_dict("records")))
out["dod_b1_threshold"] = dod_thr

# ---------------------------------------------------------------- (d) six operating days per week
days = []
for dw in (7.0, 6.0):
    r_ = dict(days=dw)
    for lab, o in (("S1 lead-acid 6.0 kWh", sim_la(E_LA_STD, days=dw)),
                   ("S2 LFP uncontrolled", sim_lfp(E_LFP_STD, 0.9, 0, days=dw)),
                   ("S2' LFP scheduled", sim_lfp(E_LFP_STD, 0.9, 1, days=dw)),
                   ("S2-f LFP x1.76 uncontrolled", sim_lfp(E_LFP_STD, 0.9, 0, days=dw, f_cal=1.76, f_cyc=1.76)),
                   ("S2'-f LFP x1.76 scheduled", sim_lfp(E_LFP_STD, 0.9, 1, days=dw, f_cal=1.76, f_cyc=1.76))):
        r_[lab] = dict(life_y=float(o["first_life"][0]), lcos=float(o["lcos"][0]))
    # deterministic break-even set life against the field-anchored LFP pack (scheduled)
    tgt = sim_lfp(E_LFP_STD, 0.9, 1, days=dw, f_cal=1.76, f_cyc=1.76)["lcos"][0]
    Nf = np.geomspace(30, 30000, 1200); o = sim_la(np.full(Nf.size, E_LA_STD), N100=Nf, days=dw)
    i = int(np.argmax(o["lcos"] <= tgt)); r_["breakeven_life_mo_field"] = float(12 * o["first_life"][i])
    days.append(r_)
print(days)
out["days_per_week"] = days

save_json(out, "breakeven_life_sobol.json")

# ---------------------------------------------------------------- figure: break-even set life vs reported lives
fig, ax = plt.subplots(figsize=(7.0, 2.9))
labs = list(be_samples)
pos = np.arange(len(labs))
data = [v[np.isfinite(v)] for v in be_samples.values()]
bp = ax.boxplot(data, positions=pos, vert=False, whis=(2.5, 97.5), widths=0.5, showfliers=False, patch_artist=True)
for b in bp["boxes"]:
    b.set_facecolor(C["sky"]); b.set_alpha(0.6)
ax.axvspan(12, 18, color=C["red"], alpha=0.12, lw=0); ax.axvspan(18, 24, color=C["orange"], alpha=0.12, lw=0)
ax.text(14.7, 1.01, "flooded sets,\nreported 12-18", ha="center", va="bottom", fontsize=6.3, transform=ax.get_xaxis_transform())
ax.text(21.5, 1.01, "sellers'\nclaims", ha="center", va="bottom", fontsize=6.3, transform=ax.get_xaxis_transform())
ax.set_yticks(pos); ax.set_yticklabels(["LFP: " + l.replace("field-anchored", "survey-anchored") for l in labs], fontsize=7)
ax.set_xlabel("Break-even flooded-set life (months)")
ax.set_xscale("log"); ax.set_xticks([6, 12, 18, 24, 36, 48, 72, 96]); ax.set_xticklabels(["6", "12", "18", "24", "36", "48", "72", "96"])
ax.set_xlim(5, 130); ax.grid(axis="y", visible=False)
fig.tight_layout(); savefig(fig, "fig12_breakeven_life")
