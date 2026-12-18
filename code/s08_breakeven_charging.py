"""Step 8: economic break-even analysis and feasibility check of the scheduled-charging strategy.

Break-even (all with the lifesim cost model, base inputs unless stated):
  LCOS_LFP is affine in the LFP pack price p (every LFP cost term that depends on p is proportional to it), so
      LCOS_LFP(p) = A + B p,   A = LCOS_LFP(0),  B = dLCOS_LFP/dp,
  and the break-even price against a lead-acid LCOS L_LA is  p* = (L_LA - A) / B.
  (a) p* versus lead-acid cycle life N100, for several LFP cell-quality multipliers.
  (b) LFP LCOS versus first-pack life (life varied through the fade multiplier) -> minimum life to match lead-acid.
  (c) LCOS gap versus electricity tariff.
Charging check: energy, power, C-rate, station load and rest SOC for uncontrolled and scheduled charging.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np, pandas as pd
from scipy.optimize import brentq
from common import save_json, load_json, savefig, plt, C, LS
from lifesim import sim_lfp, sim_la, BASE

sc = load_json("scenarios.json"); m_field = sc["m_field"]; ext = load_json("sadil_validation.json")
m_ext = ext["implied_multiplier_in_domain"]
E_LFP, DOD, STRAT = 5.0, 0.9, 1           # S3: cost-optimal LFP design (scheduled charging)
from lifesim import E_LA_STD
E_LA_OPT = sc["E_la_opt"]                 # S1b; S1 = E_LA_STD (five-battery set)


def lfp_lcos(price, m=1.0, **kw):
    return sim_lfp(E_LFP, DOD, STRAT, price_lfp=price, f_cal=m, f_cyc=m, **kw)["lcos"]


def la_lcos(E=E_LA_OPT, **kw):
    return sim_la(E, **kw)["lcos"]


# ------------------------------------------------------------- (a) break-even LFP price vs lead-acid N100
N100 = np.linspace(210, 1020, 28)
mults = {"nominal cells (×1.00)": 1.0, f"external test (×{m_ext:.2f})": m_ext, f"field-anchored (×{m_field:.2f})": m_field, "poor cells (×2.50)": 2.5}
L_la = la_lcos(N100=N100)
L_la_S1 = la_lcos(E_LA_STD, N100=N100)
pstar = {}
for lab, m in mults.items():
    A = lfp_lcos(0.0, m)[0]; B = (lfp_lcos(10000.0, m)[0] - A) / 10000.0
    pstar[lab] = dict(A=A, B=B, p_star=(L_la - A) / B, p_star_vs_S1=(L_la_S1 - A) / B)
    # linearity check against a direct evaluation at the base price
    assert abs(lfp_lcos(BASE["price_lfp"], m)[0] - (A + B * BASE["price_lfp"])) < 1e-6 * (A + B * BASE["price_lfp"])
base_i = np.argmin(abs(N100 - 400))

# N100 at which LFP (base price) and lead-acid break even, per multiplier
def n100_breakeven(m):
    Lf = lfp_lcos(BASE["price_lfp"], m)[0]
    f = lambda n: la_lcos(N100=n)[0] - Lf
    return brentq(f, 100, 20000) if f(100) * f(20000) < 0 else np.nan
n_be = {lab: n100_breakeven(m) for lab, m in mults.items()}

# ------------------------------------------------------------- (b) minimum LFP life
ms = np.geomspace(0.6, 8.0, 40)
o = sim_lfp(E_LFP, DOD, STRAT, f_cal=ms, f_cyc=ms)
life_curve = pd.DataFrame(dict(m=ms, life=o["first_life"], lcos=o["lcos"]))
min_life = {}
for n in (210, 400, 1020):
    Lt = la_lcos(N100=n)[0]
    g = lambda m: sim_lfp(E_LFP, DOD, STRAT, f_cal=m, f_cyc=m)["lcos"][0] - Lt
    try:
        m_star = brentq(g, 0.3, 40, xtol=1e-3)
        min_life[n] = dict(m_star=m_star, life=float(sim_lfp(E_LFP, DOD, STRAT, f_cal=m_star, f_cyc=m_star)["first_life"][0]), lcos_la=Lt)
    except ValueError:
        min_life[n] = dict(m_star=np.nan, life=np.nan, lcos_la=Lt)

# ------------------------------------------------------------- (c) tariff
tar = np.linspace(6, 20, 15)
gap = {}
for lab, m in (("nominal", 1.0), ("field", m_field)):
    gap[lab] = la_lcos(tariff=tar) - sim_lfp(E_LFP, DOD, STRAT, tariff=tar, f_cal=m, f_cyc=m)["lcos"]
dLdt_la = (la_lcos(tariff=12.0)[0] - la_lcos(tariff=11.0)[0])
dLdt_lfp = (lfp_lcos(BASE["price_lfp"], tariff=12.0)[0] - lfp_lcos(BASE["price_lfp"], tariff=11.0)[0])

# ------------------------------------------------------------- deterministic external-multiplier case (sensitivity, not validation)
ext_case = {}
for s in (0, 1):
    r = sim_lfp(5.12, 0.9, s, f_cal=m_ext, f_cyc=m_ext)
    ext_case["scheduled" if s else "uncontrolled"] = dict(life=float(r["first_life"][0]), lcos=float(r["lcos"][0]))

# ------------------------------------------------------------- charging feasibility
eta_rt, eta_ch, NV, P_LIMIT = 0.975, BASE["eta_charger"], 50, 40.0
meas = load_json("measured_cycle.json")["measured"]
rows = []
for name, E_day, E_nom in (("Synthetic duty, 5.0 kWh pack (S3)", BASE["E_day"], 5.0),
                           ("Synthetic duty, 5.12 kWh pack (S2)", BASE["E_day"], 5.12),
                           ("Measured duty, 5.84 kWh pack", meas["E_day_kWh"], 5.12 * meas["E_day_kWh"] / BASE["E_day"]),
                           ("Measured duty, 52 V bound, 6.33 kWh pack", meas["E_day_hi_kWh"], 5.12 * meas["E_day_hi_kWh"] / BASE["E_day"])):
    for soh in (1.0, 0.8):
        E_req = E_day / 0.985                      # energy drawn from the OCV source
        dod = E_req / (E_nom * soh)
        E_pack_in = E_day / eta_rt                 # energy into the pack terminals to restore it
        E_grid = E_pack_in / eta_ch
        P_s = E_pack_in / 8.0                      # scheduled: 23:00-07:00
        P_u = 0.2 * E_nom                          # uncontrolled: 0.2C charger, pack side
        rows.append(dict(case=name, SOH=soh, DoD=dod, rest_SOC_sched=1 - dod, E_pack_in_kWh=E_pack_in, E_grid_kWh=E_grid,
                         P_sched_pack_kW=P_s, C_sched=P_s / E_nom, P_sched_grid_kW=P_s / eta_ch,
                         charger_margin=P_u / P_s, t_unc_h=E_pack_in / P_u,
                         station_sched_kW=NV * P_s / eta_ch, station_unc_kW=NV * P_u / eta_ch,
                         max_vehicles_sched=int(P_LIMIT / (P_s / eta_ch)),
                         feasible=bool(dod <= 0.9 and P_s <= P_u and NV * P_s / eta_ch <= P_LIMIT)))
chg = pd.DataFrame(rows)
pd.set_option("display.width", 250); print(chg.round(3).to_string())

from common import DHAKA_T_MONTHLY
from lifesim import DIURNAL_AMP
T_night_min = float(DHAKA_T_MONTHLY.min() - DIURNAL_AMP)   # coldest hour of the coldest month in the ageing loop

out = dict(
    base=dict(E_lfp=E_LFP, dod=DOD, E_la_opt=E_LA_OPT, lcos_la_opt=float(la_lcos()[0]), lcos_lfp=float(lfp_lcos(BASE["price_lfp"])[0])),
    breakeven_price={k: dict(A=v["A"], B=v["B"], p_star_at_N100_400=float(v["p_star"][base_i]),
                             p_star_range=[float(v["p_star"].min()), float(v["p_star"].max())],
                             p_star_vs_S1_at_N100_400=float(v["p_star_vs_S1"][base_i])) for k, v in pstar.items()},
    N100_breakeven=n_be, min_life=min_life, tariff_slope=dict(la=dLdt_la, lfp=dLdt_lfp),
    tariff_gap={k: [float(tar[0]), float(v[0]), float(tar[-1]), float(v[-1])] for k, v in gap.items()},
    external_multiplier_case=dict(m=m_ext, **ext_case), charging=chg.to_dict("records"), T_night_min_C=T_night_min)
save_json(out, "breakeven_charging.json")
for k, v in out.items():
    if k != "charging":
        print(k, v)

# ------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.9))
cols = [C["blue"], C["green"], C["orange"], C["red"]]
for (lab, v), c, ls in zip(pstar.items(), cols, LS):
    ax[0].plot(N100, v["p_star"] / 1000, color=c, ls=ls, label=lab.replace("field-anchored", "survey-anchored").replace("external test", "Sadil cells"))
_pr = load_json("uncertainty.json")["ranges"]["price_lfp"]
ax[0].axhspan(_pr[0] / 1000, _pr[1] / 1000, color=C["grey"], alpha=0.15, lw=0)
pass  # grey band: LFP price range sampled in the Monte Carlo; explained in the caption
ax[0].axhline(BASE["price_lfp"] / 1000, color=C["grey"], lw=0.6, ls=":"); ax[0].axvline(400, color=C["grey"], lw=0.6, ls=":")
ax[0].set_xlabel("Lead-acid cycle life $N_{100}$ (cycles)"); ax[0].set_ylabel("Break-even LFP price (kTk kWh$^{-1}$)")
ax[0].set_title("(a) Maximum affordable LFP price"); ax[0].set_ylim(0, 100)
ax[0].legend(frameon=False, fontsize=5.4, loc="upper right")
lc = life_curve[np.isfinite(life_curve.lcos)]
ax[1].plot(lc.life, lc.lcos, color=C["blue"], marker="o", ms=2)
for (n, v), ls in zip(min_life.items(), (":", "--", "-.")):
    ax[1].axhline(v["lcos_la"], color=C["red"], ls=ls, lw=0.9, label=f"lead-acid, $N_{{100}}$ = {n}")
    if np.isfinite(v["life"]):
        ax[1].plot(v["life"], v["lcos_la"], "kx", ms=5)
ax[1].set_xlabel("LFP first-pack life (years)"); ax[1].set_ylabel("LCOS (Tk kWh$^{-1}$)")
ax[1].set_title("(b) Minimum LFP life"); ax[1].legend(frameon=False, fontsize=5.6, loc="upper right"); ax[1].set_ylim(0, 160)
for (lab, g), c, ls in zip(gap.items(), (C["blue"], C["orange"]), ("-", "--")):
    ax[2].plot(tar, g, color=c, ls=ls, label=f"LFP {lab.replace('field', 'survey-anchored')} cells")
ax[2].axvspan(9.6, 14.0, color=C["grey"], alpha=0.15, lw=0); ax[2].axhline(0, color="k", lw=0.6)
ax[2].set_xlabel("Electricity tariff (Tk kWh$^{-1}$)"); ax[2].set_ylabel("LCOS lead-acid − LFP (Tk kWh$^{-1}$)")
ax[2].set_title("(c) Effect of tariff"); ax[2].legend(frameon=False, fontsize=6); ax[2].set_ylim(0, 25)
fig.tight_layout(); savefig(fig, "fig11_breakeven")
