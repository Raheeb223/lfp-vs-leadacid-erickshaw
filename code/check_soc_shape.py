"""Sensitivity of the scheduled-charging benefit to the shape of the calendar SOC factor.

The PyBaMM SEI-only model (s03b) gives a flatter SOC dependence above 50 % SOC than the TUM-fitted term, and a
much lower one below 20 % SOC. Here the calendar SOC factor is replaced by the PyBaMM curve (1-year loss
relative to 50 % SOC, linear interpolation), scaled so that the stress at 50 % SOC is unchanged, and the
scheduled-vs-uncontrolled comparison of the deterministic scenarios is repeated.
"""
import numpy as np
from common import load_json, save_json
from lifesim import sim_lfp, P_CAL0

sw = load_json("pybamm_sei.json")["soc_sweep"]
S = np.array(sw["SOC"]); y = np.array(sw["pybamm_rel50"])
f50 = 1 + P_CAL0[2] * 0.5 ** P_CAL0[3]
soc_fn = lambda s: f50 * np.interp(s, S, y)          # constant beyond the sweep ends (5 % and 98 % SOC)

E = 5.12
m_field = load_json("scenarios.json")["m_field"]
out = dict(cases={})
for name, mult in (("nominal", 1.0), ("field", m_field)):
    r = {}
    for lab, fn in (("empirical", None), ("sei_shape", soc_fn)):
        u = sim_lfp(E, 0.9, 0, soc_fn=fn, f_cal=mult, f_cyc=mult); s = sim_lfp(E, 0.9, 1, soc_fn=fn, f_cal=mult, f_cyc=mult)
        r[lab] = dict(life_U=float(u["first_life"][0]), life_S=float(s["first_life"][0]),
                      gain=float(s["first_life"][0] / u["first_life"][0] - 1),
                      lcos_U=float(u["lcos"][0]), lcos_S=float(s["lcos"][0]))
    out["cases"][name] = r
    print(name, {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in r.items()})
save_json(out, "soc_shape_check.json")
