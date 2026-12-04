"""Step 5: lifetime scenarios, degradation-aware sizing (grid search), and charging-strategy comparison."""
import numpy as np, pandas as pd
from scipy.optimize import brentq
from common import save_json, savefig, plt, C, LS, MK
from lifesim import sim_lfp, sim_la, BASE

E_LFP_STD = 5.12   # 16S 100 Ah LFP pack, kWh
E_LA_STD = 4.8     # 4 x 12 V 100 Ah lead-acid, kWh

# --- field-anchored pessimistic LFP multiplier: first life of the standard LFP pack (uncontrolled) = 43.5 months
def life_at(m):
    return sim_lfp(E_LFP_STD, 0.9, 0, f_cal=m, f_cyc=m)["first_life"][0] - 43.5 / 12
m_field = brentq(life_at, 1.0, 10.0, xtol=1e-3)
print("field-anchored fade multiplier:", m_field)

# --- scenario table
scen = []
def add(name, chem, out, E, extra=""):
    scen.append(dict(scenario=name, chem=chem, E_nom=E, first_life_y=float(out["first_life"][0]), n_repl_10y=int(out["n_repl"][0]),
                     lcos=float(out["lcos"][0]), cost_per_km=float(out["cost_per_km"][0]), note=extra))

add("S1 Lead-acid, current practice", "LA", sim_la(E_LA_STD), E_LA_STD)
# lead-acid size optimisation
E_la_grid = np.round(np.arange(3.6, 14.01, 0.2), 2)
la = sim_la(E_la_grid)
i = np.nanargmin(la["lcos"]); E_la_opt = E_la_grid[i]
add("S1b Lead-acid, cost-optimal size", "LA", sim_la(E_la_opt), E_la_opt)
add("S2 LFP, same duty (uncontrolled charging)", "LFP", sim_lfp(E_LFP_STD, 0.9, 0), E_LFP_STD)
add("S2' LFP, scheduled charging", "LFP", sim_lfp(E_LFP_STD, 0.9, 1), E_LFP_STD)

# --- LFP grid search: capacity x DoD cap x strategy, for nominal and field-anchored fade
E_grid = np.round(np.arange(3.75, 14.01, 0.25), 2)
D_MAX_ALLOWED = 0.90   # engineering constraint: 10 % SOC reserve for BMS cut-off margins
D_grid =np.round(np.arange(0.5, D_MAX_ALLOWED + 1e-9, 0.05), 2)
EE, DD = np.meshgrid(E_grid, D_grid, indexing="ij")
maps = {}
opt = {}
for mult_name, m in (("nominal", 1.0), ("field", m_field)):
    for s in (0, 1):
        o = sim_lfp(EE.ravel(), DD.ravel(), s, f_cal=m, f_cyc=m)
        L = o["lcos"].reshape(EE.shape)
        maps[(mult_name, s)] = (L, o["first_life"].reshape(EE.shape))
        k = np.nanargmin(L); ie, idd = np.unravel_index(k, L.shape)
        opt[(mult_name, s)] = dict(E=E_grid[ie], dod=D_grid[idd], lcos=L[ie, idd], life=o["first_life"].reshape(EE.shape)[ie, idd])
        print(mult_name, s, opt[(mult_name, s)])

# finer grid check around each optimum
fine = {}
for key, v in opt.items():
    m = 1.0 if key[0] == "nominal" else m_field
    Ef = np.round(np.arange(max(3.5, v["E"] - 0.5), v["E"] + 0.501, 0.05), 3)
    Df = np.round(np.arange(max(0.45, v["dod"] - 0.1), min(D_MAX_ALLOWED, v["dod"] + 0.1) + 1e-9, 0.01), 3)
    A, B = np.meshgrid(Ef, Df, indexing="ij")
    o = sim_lfp(A.ravel(), B.ravel(), key[1], f_cal=m, f_cyc=m)
    L = o["lcos"].reshape(A.shape); k = np.nanargmin(L); ie, idd = np.unravel_index(k, L.shape)
    fine[key] = dict(E=Ef[ie], dod=Df[idd], lcos=L[ie, idd], rel_diff=(v["lcos"] - L[ie, idd]) / L[ie, idd])
    print("fine", key, fine[key])

o_nom = opt[("nominal", 1)]
add("S3 LFP, optimised size + DoD cap + scheduled charging", "LFP", sim_lfp(o_nom["E"], o_nom["dod"], 1), o_nom["E"], f"DoD cap {o_nom['dod']:.2f}")
add("S2-f LFP, same duty, field-anchored fade", "LFP", sim_lfp(E_LFP_STD, 0.9, 0, f_cal=m_field, f_cyc=m_field), E_LFP_STD, f"fade x{m_field:.2f}")
o_f = opt[("field", 1)]
add("S3-f LFP, optimised, field-anchored fade", "LFP", sim_lfp(o_f["E"], o_f["dod"], 1, f_cal=m_field, f_cyc=m_field), o_f["E"], f"DoD cap {o_f['dod']:.2f}; fade x{m_field:.2f}")
sc = pd.DataFrame(scen)
pd.set_option("display.width", 220)
print(sc.to_string())

# --- charging strategy effect on calendar loss (nominal), standard pack
cmp = {}
for s in (0, 1):
    o = sim_lfp(E_LFP_STD, 0.9, s, record=True)
    cmp[s] = o["traj"][:, 0]

# --- feeder / station load (50 rickshaws)
NV = 50
E_grid_lfp = BASE["E_day"] / (0.975 * 0.9); E_grid_la = BASE["E_day"] / (0.78 * 0.9)
P_lfp = 0.2 * E_LFP_STD / 0.9                   # kW per vehicle, 0.2C charging, grid side
t_lfp = E_grid_lfp / P_lfp
t_la = 9.0                                      # h, lead-acid charge duration (8-10 h reported)
P_la = E_grid_la / t_la
hours = np.arange(24)
def profile(P, t_ch, start, spread=0.0):
    prof = np.zeros(24)
    starts = start + np.linspace(-spread / 2, spread / 2, NV) if spread else np.full(NV, float(start))
    for st in starts:
        for hh in hours:
            for frac in np.linspace(0, 1, 12, endpoint=False):
                tt = hh + frac
                dt = (tt - st) % 24
                if dt < t_ch:
                    prof[hh] += P / 12
    return prof
station = dict(
    LA_uncontrolled=profile(P_la, t_la, 18.0, 1.0),
    LFP_uncontrolled=profile(P_lfp, t_lfp, 18.0, 1.0),
    # scheduled: start times spread uniformly over 23:00 .. (07:00 - t_ch) so every vehicle is full at 07:00
    LFP_scheduled=profile(E_grid_lfp / 8.0, 8.0, 23.0, 0.0),
)
peak_window = (hours >= 17) & (hours < 23)
P_LIMIT_KW = 40.0  # assumed station connection limit (50 kVA transformer at power factor 0.8)
station_stats = {k: dict(peak_kW=float(v.max()), evening_share=float(v[peak_window].sum() / v.sum()), energy_kWh=float(v.sum()),
                         within_limit=bool(v.max() <= P_LIMIT_KW)) for k, v in station.items()}
print(station_stats)

save_json(dict(m_field=m_field, scenarios=sc.to_dict("records"), E_la_opt=E_la_opt,
               opt={f"{k[0]}_{k[1]}": v for k, v in opt.items()}, fine={f"{k[0]}_{k[1]}": v for k, v in fine.items()},
               station=station_stats, station_profiles={k: v.tolist() for k, v in station.items()},
               la_grid=dict(E=E_la_grid, lcos=la["lcos"], life=la["first_life"]),
               soh_10y_uncontrolled=float(cmp[0][519]), soh_10y_scheduled=float(cmp[1][519])), "scenarios.json")

# ------------------------------------------------ figures
# Fig 7: capacity trajectories
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
yrs = np.arange(15 * 52) / 52
o = sim_la(E_LA_STD, record=True); ax[0].plot(yrs, 100 * o["traj"][:, 0], color=C["red"], lw=0.8, label="Lead-acid 4.8 kWh (S1)")
o = sim_la(E_la_opt, record=True); ax[0].plot(yrs, 100 * o["traj"][:, 0], color=C["orange"], lw=0.8, ls="--", label=f"Lead-acid {E_la_opt:.1f} kWh (S1b)")
ax[0].set_xlim(0, 4); ax[0].set_xlabel("Years in service"); ax[0].set_ylabel("Relative capacity (%)")
ax[0].set_title("(a) Lead-acid: replacement cycles"); ax[0].legend(frameon=False, loc="lower right"); ax[0].set_ylim(75, 101)
for j, (lab, kw, s, col, ls) in enumerate([
        ("LFP nominal, uncontrolled", {}, 0, C["blue"], "-"),
        ("LFP nominal, scheduled", {}, 1, C["sky"], "--"),
        (f"LFP field-anchored (x{m_field:.1f}), uncontrolled", dict(f_cal=m_field, f_cyc=m_field), 0, C["green"], "-."),
        (f"LFP field-anchored (x{m_field:.1f}), scheduled", dict(f_cal=m_field, f_cyc=m_field), 1, C["purple"], ":")]):
    o = sim_lfp(E_LFP_STD, 0.9, s, record=True, **kw)
    ax[1].plot(yrs, 100 * o["traj"][:, 0], color=col, ls=ls, label=lab)
ax[1].axhline(80, color=C["black"], lw=0.7, ls=":"); ax[1].text(0.2, 78.6, "EOL 80 %", ha="left", fontsize=7)
ax[1].set_xlabel("Years in service"); ax[1].set_title("(b) LFP 5.12 kWh: nominal vs field-anchored fade")
ax[1].legend(frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2); ax[1].set_ylim(75, 101)
fig.tight_layout(); savefig(fig, "fig07_capacity_trajectories")

# Fig 8: LCOS maps for scheduled charging (nominal and field-anchored)
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 0.95]))
for a, mult_name, title in ((ax[0], "nominal", "(a) LFP nominal fade"), (ax[1], "field", f"(b) LFP field-anchored fade (x{m_field:.1f})")):
    L, _ = maps[(mult_name, 1)]
    lev = np.linspace(np.nanmin(L), min(np.nanmax(L), np.nanmin(L) * 1.8), 12)
    cs = a.contourf(D_grid * 100, E_grid, L, levels=lev, cmap="viridis_r", extend="max")
    a.contour(D_grid * 100, E_grid, L, levels=lev, colors="k", linewidths=0.3)
    o_ = opt[(mult_name, 1)]
    a.plot(o_["dod"] * 100, o_["E"], "*", color="white", mec="k", ms=10)
    a.set_xlabel("Maximum allowed DoD (%)"); a.set_title(title)
    cb = fig.colorbar(cs, ax=a, fraction=0.05, pad=0.02); cb.set_label("LCOS (Tk/kWh)", fontsize=7); cb.ax.tick_params(labelsize=6)
    a.grid(False)
ax[0].set_ylabel("LFP pack energy (kWh)")
# panel c: LCOS vs size at DoD cap 1.0, both strategies + lead-acid grid
for (mult_name, s), col, ls, lab in ((("nominal", 0), C["blue"], "-", "LFP nominal, uncontrolled"), (("nominal", 1), C["sky"], "--", "LFP nominal, scheduled"),
                                     (("field", 0), C["green"], "-.", "LFP field, uncontrolled"), (("field", 1), C["purple"], ":", "LFP field, scheduled")):
    L, _ = maps[(mult_name, s)]
    ax[2].plot(E_grid, np.nanmin(L, axis=1), color=col, ls=ls, label=lab)
okla = la["first_life"] > 0.1
ax[2].plot(E_la_grid[okla], la["lcos"][okla], color=C["red"], lw=1.2, label="Lead-acid")
ax[2].set_ylim(20, 160); ax[2].set_xlim(4, 14); ax[2].set_xlabel("Pack energy (kWh)"); ax[2].set_ylabel("Best LCOS over DoD caps (Tk/kWh)")
ax[2].set_title("(c) Size trade-off"); ax[2].legend(frameon=False, fontsize=5.8)
fig.tight_layout(); savefig(fig, "fig08_lcos_maps")

# Fig 9: station load profiles
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for (k, v), col, ls in zip(station.items(), (C["red"], C["blue"], C["green"]), ("-", "--", "-.")):
    ax.step(hours, v, where="post", color=col, ls=ls, label=k.replace("_", ", "))
ax.axhline(P_LIMIT_KW, color=C["black"], lw=0.8, ls=":"); ax.text(0.2, P_LIMIT_KW + 1, f"assumed connection limit {P_LIMIT_KW:.0f} kW", fontsize=6.5)
ax.axvspan(17, 23, color=C["grey"], alpha=0.15, lw=0); ax.text(20, 3, "evening\npeak\n(assumed)", ha="center", fontsize=6.5)
ax.set_xlabel("Hour of day"); ax.set_ylabel("Station load, 50 vehicles (kW)"); ax.set_xticks(range(0, 25, 3)); ax.legend(frameon=False, fontsize=6.5)
fig.tight_layout(); savefig(fig, "fig09_station_load")


