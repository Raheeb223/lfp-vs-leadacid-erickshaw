"""Step 10: robustness checks requested in review.

(a) Consistent field-anchored Monte Carlo case (lead-acid life from reported 8-18 / 8-24 months AND LFP fade
    multiplier 1.76-2.5) under a wider discount-rate range, including rates typical of informal credit.
(b) Hot-pack and cycle-ageing activation energy: battery temperature offsets of +5 and +10 K (sun-exposed or enclosed
    under-seat packs, heatwaves) and Ea_y set to the 31.7 kJ/mol of Wang et al. (2011) instead of the fitted 2.5 kJ/mol.
(c) DoD limit under parameter uncertainty: the grid-search optimum (pack size x DoD limit) repeated for every
    bootstrap parameter set, so that the unresolved DoD coefficient b1 is propagated jointly with the other parameters.
(d) Decision re-optimised per Monte Carlo sample: LFP DoD limit and pack size, and lead-acid pack size, chosen per
    sample instead of fixed designs.
(e) Lead-acid end-of-life symmetry: lead-acid without the rate (0.90) and discharge-efficiency (0.92) derating, i.e.
    end of life by the same usable-capacity rule as LFP.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import norm
from common import save_json, load_json, RES, SEED
from lifesim import sim_lfp, sim_la, BASE, E_LA_STD, n100_for_life

sys.stdout.reconfigure(encoding="utf-8")
pd.set_option("display.width", 220)
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
P_CAL0 = np.array(load_json("fade_fit.json")["p_cal"]); P_CYC0 = np.array(load_json("fade_fit.json")["p_cyc"])
EA_WANG = 31700.0                                   # J/mol, Wang et al. (2011), low C-rate
ev = load_json("leadacid_evidence.json"); mit = load_json("mit_sla_validation.json")
RANGES = load_json("uncertainty.json")["ranges"]; names = list(RANGES)
lo = np.array([v[0] for v in RANGES.values()]); hi = np.array([v[1] for v in RANGES.values()])
N = 4000
out = {}

# ---------------------------------------------------------------- common sampling (identical to s06b / s06c)
rng = np.random.default_rng(SEED)
U = norm.cdf(rng.standard_normal((N, len(names))))
idx = rng.integers(0, len(boot), N)
X = lo + (hi - lo) * U
col = lambda k: U[:, names.index(k)]
e_lo, e_hi = mit["eta_Wh_range"]
LA_MIT = dict(eta_la=e_lo + (e_hi - e_lo) * col("eta_la"))
_d = {k: X[:, i] for i, k in enumerate(names)}
_Ed = _d["wh_km"] * _d["km_day"] / 1000


def _anchor(m_lo, m_hi, dT_extra=0.0):
    """N100 per sample reproducing a set life drawn from the reported range (five-battery set scaled to demand)."""
    tgt = (m_lo + (m_hi - m_lo) * col("N100")) / 12
    return n100_for_life(tgt, E_LA_STD * _Ed / BASE["E_day"], E_day=_Ed, dT_amb=_d["dT_amb"] + dT_extra, T2_la=_d["T2_la"], k_la=_d["k_la"])


FIELD18 = dict(LA_MIT, N100=_anchor(8, 18), cell_mult=1.76 + 0.74 * col("cell_mult"))
FIELD24 = dict(LA_MIT, N100=_anchor(8, 24), cell_mult=1.76 + 0.74 * col("cell_mult"))


def inputs(over):
    d = {k: X[:, i].copy() for i, k in enumerate(names)}
    d.update({k: np.broadcast_to(v, (N,)).astype(float) for k, v in over.items()})
    return d


def run(over, E_lfp=5.12, dod=0.9, E_la=E_LA_STD, pcyc=None):
    d = inputs(over)
    E_day = d["wh_km"] * d["km_day"] / 1000; s = E_day / BASE["E_day"]
    cm = dict(E_day=E_day, km_day=d["km_day"], dT_amb=d["dT_amb"], tariff=d["tariff"], r=d["r"])
    py = boot[idx, 5:].copy() if pcyc is None else pcyc
    lfp = sim_lfp(E_lfp * s, dod, 1, p_cal=boot[idx, :5], p_cyc=py, f_cal=d["cell_mult"], f_cyc=d["cell_mult"],
                  price_lfp=d["price_lfp"], charger_lfp=d["charger_lfp"], **cm)
    la = sim_la(E_la * s, price_la=d["price_la"], N100=d["N100"], k_la=d["k_la"], T2_la=d["T2_la"], eta_la=d["eta_la"],
                scrap_la=d["scrap_la"], eta_dis_la=d.get("eta_dis_la", 0.92), u_la=d.get("u_la", 0.90), **cm)
    return lfp, la


def summ(lfp, la):
    return dict(p_lfp_cheaper=float(np.mean(lfp["lcos"] < la["lcos"])), lcos_lfp_med=float(np.nanmedian(lfp["lcos"])),
                lcos_la_med=float(np.median(la["lcos"])), life_lfp_med_y=float(np.median(lfp["first_life"])),
                life_la_med_mo=float(12 * np.median(la["first_life"])))


CASES = dict(model=dict(), field18=FIELD18, field24=FIELD24)

# ---------------------------------------------------------------- (a) discount rate
disc = []
for cname, over in CASES.items():
    for r in (0.06, 0.12, 0.25, 0.40, 0.60):
        disc.append(dict(case=cname, r=r, **summ(*run(dict(over, r=r)))))
    rr = 0.06 + 0.54 * col("r")                         # wide uniform range 6-60 %
    disc.append(dict(case=cname, r="U(0.06,0.60)", **summ(*run(dict(over, r=rr)))))
disc = pd.DataFrame(disc); print(disc.round(3).to_string(index=False)); out["discount"] = disc.to_dict("records")

# ---------------------------------------------------------------- (b) temperature and Ea_y
temp = []
pcyc_wang = boot[idx, 5:].copy(); pcyc_wang[:, 1] = EA_WANG
for cname, over in CASES.items():
    for dT in (0.0, 5.0, 10.0):
        for ea_lab, pc in (("fitted", None), ("Wang 31.7 kJ/mol", pcyc_wang)):
            temp.append(dict(case=cname, dT_pack=dT, Ea_y=ea_lab, **summ(*run(dict(over, dT_amb=X[:, names.index("dT_amb")] + dT), pcyc=pc))))
temp = pd.DataFrame(temp); print(temp.round(3).to_string(index=False)); out["temperature_mc"] = temp.to_dict("records")
# deterministic lives (S2 design, uncontrolled and scheduled) at base inputs
det = []
for mult in (1.0, 1.76):
    for dT in (0.0, 5.0, 10.0):
        for ea_lab, ea in (("fitted", P_CYC0[1]), ("Wang 31.7 kJ/mol", EA_WANG)):
            py = P_CYC0.copy(); py[1] = ea
            u = sim_lfp(5.12, 0.9, 0, p_cyc=py, f_cal=mult, f_cyc=mult, dT_amb=dT)
            s = sim_lfp(5.12, 0.9, 1, p_cyc=py, f_cal=mult, f_cyc=mult, dT_amb=dT)
            la = sim_la(E_LA_STD, dT_amb=dT)
            det.append(dict(mult=mult, dT_pack=dT, Ea_y=ea_lab, life_unc=float(u["first_life"][0]), life_sch=float(s["first_life"][0]),
                            gain_sched=float(s["first_life"][0] / u["first_life"][0] - 1), lcos_lfp_sch=float(s["lcos"][0]),
                            lcos_gain_sched=float(1 - s["lcos"][0] / u["lcos"][0]),
                            lcos_la=float(la["lcos"][0]), life_la_mo=float(12 * la["first_life"][0])))
det = pd.DataFrame(det); print(det.round(3).to_string(index=False)); out["temperature_det"] = det.to_dict("records")

# ---------------------------------------------------------------- (c) DoD optimum per bootstrap parameter set
caps = np.array([0.5, 0.6, 0.7, 0.8, 0.9]); fac = np.array([0.9, 0.95, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0])
E_req = BASE["E_day"] / 0.985
nb = len(boot)
dodopt = []
for mult in (1.0, 1.76):
    G = [(c, f) for c in caps for f in fac]
    cc = np.repeat([g[0] for g in G], nb); ff = np.repeat([g[1] for g in G], nb)
    E = E_req / (0.8 * cc) * ff
    bi = np.tile(np.arange(nb), len(G))
    o = sim_lfp(E, cc, 1, p_cal=boot[bi, :5], p_cyc=boot[bi, 5:], f_cal=mult, f_cyc=mult)
    L = np.where(np.isnan(o["lcos"]), np.inf, o["lcos"]).reshape(len(G), nb)
    best = L.argmin(0); cap_best = np.array([G[i][0] for i in best])
    best_by_cap = np.array([L[[j for j, g in enumerate(G) if g[0] == c]].min(0) for c in caps])   # (caps, nb)
    pen80 = best_by_cap[caps == 0.8][0] / best_by_cap[caps == 0.9][0] - 1
    b1 = boot[:, 7]
    dodopt.append(dict(mult=mult, n_sets=nb, share_cap90_optimal=float(np.mean(cap_best == 0.9)),
                       share_cap_ge80_optimal=float(np.mean(cap_best >= 0.8)),
                       cost_penalty_cap80_vs90_median=float(np.median(pen80)), cost_penalty_cap80_vs90_p2_5=float(np.percentile(pen80, 2.5)),
                       cost_penalty_cap80_vs90_p97_5=float(np.percentile(pen80, 97.5)),
                       b1_median_where_lower_cap_optimal=float(np.median(b1[cap_best < 0.9])) if np.any(cap_best < 0.9) else None,
                       max_gain_from_lower_cap=float(np.max(1 - L.min(0) / best_by_cap[caps == 0.9][0]))))
dodopt = pd.DataFrame(dodopt); print(dodopt.round(4).to_string(index=False)); out["dod_bootstrap"] = dodopt.to_dict("records")

# ---------------------------------------------------------------- (d) design re-optimised per Monte Carlo sample
reopt = []
lfp_designs = [(c, f) for c in (0.7, 0.8, 0.9) for f in (0.95, 1.0, 1.1, 1.25, 1.5)]
la_sizes = (4.8, 5.4, 6.0, 6.6, 7.2, 8.4, 9.6, 12.0)
# In the model-only case lead-acid life follows from the cycle-life model, so the lead-acid set size can be optimised
# too. In the field-anchored cases the set life is the life reported for the sets actually in use, so resizing the
# lead-acid set would be inconsistent with the anchor: only the LFP design is re-optimised there.
for cname, over in CASES.items():
    LL = []
    for c, f in lfp_designs:
        lfp, _ = run(over, E_lfp=E_req / (0.8 * c) * f, dod=c)
        LL.append(np.where(np.isnan(lfp["lcos"]), np.inf, lfp["lcos"]))
    LL = np.array(LL); lfp_best = LL.min(0); dbest = LL.argmin(0)
    fixed_lfp, fixed_la = run(over)
    row = dict(case=cname, p_fixed=float(np.mean(fixed_lfp["lcos"] < fixed_la["lcos"])),
               p_lfp_reoptimised=float(np.mean(lfp_best < fixed_la["lcos"])),
               share_lfp_cap90=float(np.mean(np.array([lfp_designs[i][0] for i in dbest]) == 0.9)),
               lcos_lfp_best_med=float(np.median(lfp_best)), lcos_la_fixed_med=float(np.median(fixed_la["lcos"])))
    if cname == "model":
        LA = np.array([run(over, E_la=e)[1]["lcos"] for e in la_sizes]); la_best = LA.min(0)
        row.update(p_both_reoptimised=float(np.mean(lfp_best < la_best)), lcos_la_best_med=float(np.median(la_best)),
                   la_size_share={str(e): float(np.mean(LA.argmin(0) == i)) for i, e in enumerate(la_sizes)},
                   p_both_reopt_nominal_cells=None)
        # same with nominal LFP cells (multiplier 1) to show the role of cell quality
        LLn = np.array([np.where(np.isnan(v := run(dict(over, cell_mult=1.0), E_lfp=E_req / (0.8 * c) * f, dod=c)[0]["lcos"]), np.inf, v)
                        for c, f in lfp_designs]).min(0)
        row["p_both_reopt_nominal_cells"] = float(np.mean(LLn < la_best))
        row["p_both_reopt_mult_ge_1p76"] = float(np.mean((lfp_best < la_best)[X[:, names.index("cell_mult")] >= 1.76]))
    reopt.append(row)
reopt = pd.DataFrame(reopt); print(reopt.to_string(index=False)); out["reoptimised"] = reopt.to_dict("records")

# ---------------------------------------------------------------- (e) lead-acid derating symmetry
sym = []
for cname, over in CASES.items():
    if cname != "model":
        continue   # field-anchored lead-acid lives already include whatever derating the real sets have
    for lab, o2 in (("derated (base)", {}), ("reserve 0.90 only", dict(eta_dis_la=1.0)), ("no derating", dict(u_la=1.0, eta_dis_la=1.0))):
        sym.append(dict(case=cname, lead_acid=lab, **summ(*run(dict(over, **o2)))))
for lab, kw in (("derated (base)", {}), ("reserve 0.90 only", dict(eta_dis_la=1.0)), ("no derating", dict(u_la=1.0, eta_dis_la=1.0))):
    for E in (4.8, E_LA_STD):
        o = sim_la(E, **kw)
        sym.append(dict(case="deterministic", lead_acid=f"{lab}, {E} kWh", lcos_la_med=float(o["lcos"][0]), life_la_med_mo=float(12 * o["first_life"][0])))
sym = pd.DataFrame(sym); print(sym.round(3).to_string(index=False)); out["leadacid_symmetry"] = sym.to_dict("records")

save_json(out, "robustness.json")
