"""Step 3b: physics-based cross-check of the calendar-ageing trends with PyBaMM (plan step E).

Not a second calibration. A single-particle model of an A123-type LFP/graphite cell (PyBaMM parameter set
Prada2013) with SEI growth ("ec reaction limited": SEI reaction kinetics coupled with solvent transport through
the film, Yang et al. 2017) and SEI parameters taken from the OKane2022 graphite set, all left at their published
values. The cell is stored for one year at SOC 10/50/100 % and 25/40 degC. Trends are compared with the empirical
calendar term fitted on the TUM data:
  - time exponent (log-log slope of loss of lithium inventory between 30 and 365 days) vs z_c;
  - ordering and ratio of loss between high and low SOC vs the fitted SOC factor.
The temperature trend is NOT an independent check, because the SEI activation energy is a model input.
"""
import numpy as np, pandas as pd, pybamm, time, os
import fade_model as fm
from common import load_json, save_json, savefig, plt, C, LS, PROC

fit = load_json("fade_fit.json"); p_cal = np.array(fit["p_cal"])
boot = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "fade_bootstrap.npy"))

SEI_KEYS = ["Ratio of lithium moles to SEI moles", "SEI partial molar volume [m3.mol-1]", "SEI resistivity [Ohm.m]",
            "Initial SEI thickness [m]", "SEI growth activation energy [J.mol-1]", "SEI open-circuit potential [V]",
            "SEI kinetic rate constant [m.s-1]", "EC initial concentration in electrolyte [mol.m-3]", "EC diffusivity [m2.s-1]"]
ok = pybamm.ParameterValues("OKane2022")


def params(T_C, lam):
    p = pybamm.ParameterValues("Prada2013")
    p.update({k: ok[k] for k in SEI_KEYS}, check_already_exists=False)
    p.update({"Ambient temperature [K]": T_C + 273.15, "Initial temperature [K]": T_C + 273.15,
              "Current function [A]": 0.0,
              "SEI kinetic rate constant [m.s-1]": lam * ok["SEI kinetic rate constant [m.s-1]"],
              "EC diffusivity [m2.s-1]": lam * ok["EC diffusivity [m2.s-1]"]})
    return p


DAY = 86400.0
SOCS = (0.1, 0.5, 0.98)            # 100 % SOC trips the maximum-voltage event at t = 0; 98 % is used instead
t_eval = np.concatenate([[0], np.logspace(np.log10(0.05 * DAY), np.log10(365 * DAY), 120)])


def run(T_C, soc, lam):
    model = pybamm.lithium_ion.SPM({"SEI": "ec reaction limited"})
    sim = pybamm.Simulation(model, parameter_values=params(T_C, lam), solver=pybamm.IDAKLUSolver(rtol=1e-7, atol=1e-9))
    sol = sim.solve(t_eval, initial_soc=soc)
    return sol["Time [s]"].entries / DAY, sol["Loss of lithium inventory [%]"].entries / 100


# One scale factor on the SEI rate constants, set so that 1-year loss at 25 degC / 50 % SOC equals the
# empirical calendar term. Only the magnitude is matched; the time and SOC trends remain free.
target = float(fm.q_cal(p_cal, 365 * 24, 25, 0.5))
lo, hi = -6.0, 0.0                 # log10(lambda)
for _ in range(30):
    mid = 0.5 * (lo + hi)
    if run(25, 0.5, 10 ** mid)[1][-1] > target:
        hi = mid
    else:
        lo = mid
lam = 10 ** (0.5 * (lo + hi))
print(f"SEI rate scale factor lambda = {lam:.3e} (target 1-y loss {target:.4f})", flush=True)

rows, traces = [], []
for T_C in (25, 40):
    for soc in SOCS:
        t0 = time.time()
        t, lli = run(T_C, soc, lam)
        m = (t >= 30) & (t <= 365)
        z = np.polyfit(np.log(t[m]), np.log(lli[m]), 1)[0]
        rows.append(dict(T_C=T_C, SOC=soc, LLI_1y=lli[-1], z_30_365d=z, emp_1y=float(fm.q_cal(p_cal, 365 * 24, T_C, soc)),
                         runtime_s=time.time() - t0))
        traces += [dict(T_C=T_C, SOC=soc, t_d=a, LLI=b) for a, b in zip(t, lli)]
        print(rows[-1], flush=True)

res = pd.DataFrame(rows); tr = pd.DataFrame(traces)
tr.to_csv(os.path.join(PROC, "pybamm_sei_calendar.csv"), index=False)


def ratio(df, T):
    g = df[df.T_C == T].set_index("SOC").LLI_1y
    return g[0.98] / g[0.1], g[0.5] / g[0.1]


emp_ratio = lambda pc, s: (1 + pc[2] * s ** pc[3]) / (1 + pc[2] * 0.1 ** pc[3])
bt_hi = np.array([emp_ratio(b[:5], 0.98) for b in boot]); bt_mid = np.array([emp_ratio(b[:5], 0.5) for b in boot])
# TUM measured ratios at 25 and 40 degC (end of test) for comparison, from the calendar data used in the fit
out = dict(
    model="PyBaMM %s SPM, SEI 'ec reaction limited', Prada2013 + OKane2022 SEI parameters" % pybamm.__version__,
    sei_rate_scale=lam, magnitude_target_25C_50SOC_1y=target, runs=res.to_dict("records"),
    z_pybamm_range=[float(res.z_30_365d.min()), float(res.z_30_365d.max())],
    z_empirical=float(p_cal[4]), z_empirical_boot95=[float(fit["boot_lo"][4]), float(fit["boot_hi"][4])],
    ratio_98_10_pybamm={str(T): float(ratio(res, T)[0]) for T in (25, 40)},
    ratio_50_10_pybamm={str(T): float(ratio(res, T)[1]) for T in (25, 40)},
    ratio_98_10_empirical=float(emp_ratio(p_cal, 0.98)), ratio_98_10_empirical_boot95=np.percentile(bt_hi, [2.5, 97.5]).tolist(),
    ratio_50_10_empirical=float(emp_ratio(p_cal, 0.5)), ratio_50_10_empirical_boot95=np.percentile(bt_mid, [2.5, 97.5]).tolist(),
    ratio_40_25_pybamm_at_50SOC=float(res[(res.T_C == 40) & (res.SOC == 0.5)].LLI_1y.iloc[0] / res[(res.T_C == 25) & (res.SOC == 0.5)].LLI_1y.iloc[0]),
    note_temperature="SEI activation energy is an input of the physics model; temperature trend is not an independent check.")
save_json(out, "pybamm_sei.json")
print({k: v for k, v in out.items() if k != "runs"})


# SOC sweep at 25 degC: 1-year loss relative to 50 % SOC
SW = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98])
sw_pb = np.array([run(25, s, lam)[1][-1] for s in SW])
sw_pb_rel = sw_pb / sw_pb[SW == 0.5][0]
emp_rel = lambda pc: (1 + pc[2] * SW ** pc[3]) / (1 + pc[2] * 0.5 ** pc[3])
sw_emp = emp_rel(p_cal); sw_bt = np.array([emp_rel(b[:5]) for b in boot]); sw_lo, sw_hi = np.percentile(sw_bt, [2.5, 97.5], axis=0)
out.update(soc_sweep=dict(SOC=SW, pybamm_rel50=sw_pb_rel, empirical_rel50=sw_emp, empirical_lo=sw_lo, empirical_hi=sw_hi))
save_json(out, "pybamm_sei.json")

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8))
col = {0.1: C["blue"], 0.5: C["green"], 0.98: C["red"]}
for (T_C, soc), g in tr[tr.t_d > 0].groupby(["T_C", "SOC"]):
    ax[0].loglog(g.t_d, 100 * g.LLI, color=col[soc], ls="-" if T_C == 25 else "--", lw=1.1,
                 label=f"{int(round(soc * 100))} % SOC" if T_C == 25 else None)
ax[0].plot([], [], color="k", ls="-", label="25 °C"); ax[0].plot([], [], color="k", ls="--", label="40 °C")
ax[0].set_xlim(1, 365); ax[0].set_ylim(1e-3, 20)
ax[0].set_xlabel("Storage time (days)"); ax[0].set_ylabel("Loss of lithium inventory (%)")
ax[0].set_title("(a) PyBaMM SEI model, storage")
ax[0].legend(frameon=False, fontsize=6.3, loc="lower right", ncol=2)
ax[0].text(0.03, 0.95, f"slope (30–365 d): {res[res.SOC >= 0.5].z_30_365d.min():.2f}–{res[res.SOC >= 0.5].z_30_365d.max():.2f} at 50–98 % SOC,\n"
           f"{res[res.SOC == 0.1].z_30_365d.mean():.2f} at 10 % SOC;  empirical $z_c$ = {p_cal[4]:.2f}",
           transform=ax[0].transAxes, va="top", fontsize=6.3)
ax[1].fill_between(100 * SW, sw_lo, sw_hi, color=C["blue"], alpha=0.15, lw=0, label="empirical, bootstrap 95%")
ax[1].semilogy(100 * SW, sw_emp, color=C["blue"], label="empirical (TUM fit)")
ax[1].semilogy(100 * SW, sw_pb_rel, color=C["orange"], ls="--", marker="o", ms=3, label="PyBaMM SEI")
ax[1].set_xlabel("Storage SOC (%)"); ax[1].set_ylabel("1-year loss relative to 50 % SOC")
ax[1].set_title("(b) SOC dependence, 25 °C"); ax[1].set_xlim(0, 100)
ax[1].legend(frameon=False, fontsize=6.3, loc="lower right")
fig.tight_layout(w_pad=1.2); savefig(fig, "fig05b_pybamm_sei")
