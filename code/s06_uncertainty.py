"""Step 6: Monte Carlo uncertainty propagation and Sobol global sensitivity analysis."""
import os
import numpy as np, pandas as pd
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze
from common import save_json, load_json, savefig, plt, C, SEED, RES
from lifesim import sim_lfp, sim_la, BASE, E_LFP_STD, E_LA_STD

rng = np.random.default_rng(SEED)
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
m_field = load_json("scenarios.json")["m_field"]
E_DAY0 = BASE["E_day"]
_mit = load_json("mit_sla_validation.json")
T2_RANGE = (round(_mit["T2_implied_range"][0]), round(_mit["T2_implied_range"][1]))   # 12-34 K measured (MIT)

RANGES = dict(  # name: (low, high)  -- uniform unless noted
    price_lfp=(16000, 23000), price_la=(7500, 10000), tariff=(9.6, 14.0), r=(0.06, 0.18),
    wh_km=(30, 50), km_day=(80, 130), dT_amb=(-1.0, 2.0), cell_mult=(1.0, 2.5),
    N100=(210, 1020), k_la=(0.8, 1.3), T2_la=T2_RANGE, eta_la=(0.70, 0.85), scrap_la=(0.0, 4160.0), charger_lfp=(5000, 10000),
)
LABELS = dict(price_lfp="LFP price", price_la="Lead-acid price", tariff="Electricity tariff", r="Discount rate",
              wh_km="Specific energy (Wh/km)", km_day="Daily distance", dT_amb="Ambient temperature offset",
              cell_mult="LFP cell-quality fade multiplier", N100="Lead-acid cycle life at 100 % DoD",
              k_la="Lead-acid DoD exponent", T2_la="Lead-acid temperature doubling interval", eta_la="Lead-acid efficiency",
              scrap_la="Lead-acid scrap credit", charger_lfp="LFP charger cost")


def run(X, p_cal=None, p_cyc=None, mult_cal=None, mult_cyc=None, two_stage=False):
    d = {k: X[:, i] for i, k in enumerate(RANGES)}
    E_day = d["wh_km"] * d["km_day"] / 1000
    scale = E_day / E_DAY0                     # packs sized to the demand so that DoD is unchanged
    common = dict(E_day=E_day, km_day=d["km_day"], dT_amb=d["dT_amb"], tariff=d["tariff"], r=d["r"])
    mc = d["cell_mult"] if mult_cal is None else mult_cal
    my = d["cell_mult"] if mult_cyc is None else mult_cyc
    lfp_s = sim_lfp(E_LFP_STD * scale, 0.9, 1, p_cal=p_cal, p_cyc=p_cyc, f_cal=mc, f_cyc=my,
                    price_lfp=d["price_lfp"], charger_lfp=d["charger_lfp"], **common)
    lfp_u = sim_lfp(E_LFP_STD * scale, 0.9, 0, p_cal=p_cal, p_cyc=p_cyc, f_cal=mc, f_cyc=my,
                    price_lfp=d["price_lfp"], charger_lfp=d["charger_lfp"], **common)
    if two_stage:
        lfp_2 = sim_lfp(E_LFP_STD * scale, 0.9, 2, p_cal=p_cal, p_cyc=p_cyc, f_cal=mc, f_cyc=my,
                        price_lfp=d["price_lfp"], charger_lfp=d["charger_lfp"], **common)
        return lfp_s, lfp_u, lfp_2
    la = sim_la(E_LA_STD * scale, price_la=d["price_la"], N100=d["N100"], k_la=d["k_la"], T2_la=d["T2_la"],
                eta_la=d["eta_la"], scrap_la=d["scrap_la"], **common)
    return lfp_s, lfp_u, la


# ---------------------------------------------------------------- Monte Carlo (fade parameters from bootstrap)
N = 4000
lo = np.array([v[0] for v in RANGES.values()]); hi = np.array([v[1] for v in RANGES.values()])
X = lo + (hi - lo) * rng.random((N, len(RANGES)))
idx = rng.integers(0, len(boot), N)
lfp_s, lfp_u, la = run(X, p_cal=boot[idx, :5], p_cyc=boot[idx, 5:])
# nominal-cell MC (cell_mult = 1) to isolate parameter uncertainty in the fitted fade model
lfp_s1, lfp_u1, _ = run(X, p_cal=boot[idx, :5], p_cyc=boot[idx, 5:], mult_cal=np.ones(N), mult_cyc=np.ones(N))
_, _, lfp_2 = run(X, p_cal=boot[idx, :5], p_cyc=boot[idx, 5:], two_stage=True)


def summ(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return dict(median=float(np.median(a)), lo95=float(np.percentile(a, 2.5)), hi95=float(np.percentile(a, 97.5)), mean=float(a.mean()))


mc = dict(
    lcos_lfp_sched=summ(lfp_s["lcos"]), lcos_lfp_unc=summ(lfp_u["lcos"]), lcos_la=summ(la["lcos"]),
    life_lfp_sched=summ(lfp_s["first_life"]), life_lfp_unc=summ(lfp_u["first_life"]), life_la=summ(la["first_life"]),
    life_lfp_sched_nominal=summ(lfp_s1["first_life"]), life_lfp_unc_nominal=summ(lfp_u1["first_life"]),
    lcos_lfp_sched_nominal=summ(lfp_s1["lcos"]),
    cpk_lfp_sched=summ(lfp_s["cost_per_km"]), cpk_la=summ(la["cost_per_km"]),
    ratio_la_over_lfp=summ(la["lcos"] / lfp_s["lcos"]),
    p_lfp_cheaper=float(np.mean(lfp_s["lcos"] < la["lcos"])),
    p_sched_better=float(np.mean(lfp_s["lcos"] <= lfp_u["lcos"])),
    life_gain_sched=summ(lfp_s["first_life"] / lfp_u["first_life"] - 1),
    lcos_gain_sched=summ(1 - lfp_s["lcos"] / lfp_u["lcos"]),
    life_gain_two_stage=summ(lfp_2["first_life"] / lfp_u["first_life"] - 1),
    lcos_gain_two_stage=summ(1 - lfp_2["lcos"] / lfp_u["lcos"]),
    life_gain_sched_nominal=summ(lfp_s1["first_life"] / lfp_u1["first_life"] - 1),
    lcos_gain_sched_nominal=summ(1 - lfp_s1["lcos"] / np.where(np.isfinite(lfp_u1["lcos"]), lfp_u1["lcos"], np.nan)),
    frac_life_capped15=float(np.mean(lfp_s1["first_life"] >= 15)),
    N=N,
)
for k, v in mc.items():
    print(k, v)

# ---------------------------------------------------------------- Sobol (nominal fade parameters)
problem = dict(num_vars=len(RANGES), names=list(RANGES), bounds=[list(v) for v in RANGES.values()])
XS = sobol_sample.sample(problem, 1024, calc_second_order=False, seed=SEED)
s_lfp, _, s_la = run(XS)
Y = dict(LCOS_LFP=s_lfp["lcos"], LCOS_LA=s_la["lcos"], DIFF=s_la["lcos"] - s_lfp["lcos"])
sob = {}
for k, y in Y.items():
    y = np.where(np.isfinite(y), y, np.nanmedian(y))
    r = sobol_analyze.analyze(problem, y, calc_second_order=False, seed=SEED)
    sob[k] = pd.DataFrame(dict(S1=r["S1"], S1_conf=r["S1_conf"], ST=r["ST"], ST_conf=r["ST_conf"]), index=problem["names"])
    print(k); print(sob[k].round(3).sort_values("ST", ascending=False).to_string())

save_json(dict(mc=mc, ranges=RANGES, sobol={k: v.reset_index().to_dict("records") for k, v in sob.items()}, n_sobol=len(XS)), "uncertainty.json")

# ---------------------------------------------------------------- figures
fig = plt.figure(figsize=(7.2, 5.0)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05])
ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
bins = np.linspace(0, 15, 61)
ax[0].hist(la["first_life"], bins=bins, color=C["red"], alpha=0.75, label="Lead-acid (S1)")
ax[0].hist(lfp_u["first_life"], bins=bins, color=C["blue"], alpha=0.55, label="LFP, uncontrolled")
ax[0].hist(lfp_s["first_life"], bins=bins, histtype="step", color=C["black"], lw=1.1, label="LFP, scheduled")
ax[0].set_xlabel("First-pack life (years)"); ax[0].set_ylabel("Monte Carlo samples"); ax[0].set_title("(a) Battery life, N = 4000")
ax[0].legend(frameon=False, fontsize=6.5, loc="upper right"); ax[0].text(14.9, ax[0].get_ylim()[1] * 0.3, "life capped\nat 15 y", ha="right", fontsize=6)
b2 = np.linspace(10, 120, 56)          # samples above 120 Tk/kWh are put in the last bin
ax[1].hist(np.clip(la["lcos"], 0, 119.9), bins=b2, color=C["red"], alpha=0.75, label="Lead-acid (S1)")
ax[1].hist(np.clip(lfp_s["lcos"], 0, 119.9), bins=b2, color=C["blue"], alpha=0.6, label="LFP, scheduled")
ax[1].set_xlabel("LCOS (Tk/kWh delivered)"); ax[1].set_title(f"(b) Cost; LFP cheaper in {100 * mc['p_lfp_cheaper']:.0f}% of samples")
ax[1].legend(frameon=False, fontsize=6.5, loc="upper right")
df = sob["DIFF"].sort_values("ST")
yy = np.arange(len(df))
ax[2].barh(yy + 0.2, df.ST, height=0.38, color=C["blue"], xerr=df.ST_conf, error_kw=dict(lw=0.6), label="Total-order $S_T$")
ax[2].barh(yy - 0.2, df.S1.clip(lower=0), height=0.38, color=C["orange"], xerr=df.S1_conf, error_kw=dict(lw=0.6), label="First-order $S_1$")
ax[2].set_yticks(yy); ax[2].set_yticklabels([LABELS[i] for i in df.index], fontsize=6.5)
ax[2].set_xlabel("Sobol index"); ax[2].set_title("(c) Drivers of LCOS gap (LA - LFP)"); ax[2].legend(frameon=False, fontsize=6, loc="lower right")
fig.tight_layout(); savefig(fig, "fig10_uncertainty_sensitivity")

