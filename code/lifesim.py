"""Vectorised long-horizon ageing and cost simulator for e-rickshaw batteries (LFP and lead-acid).

All inputs may be scalars or arrays of length N (one value per scenario / Monte Carlo sample).
Time step: one week (7 identical days), horizon for life: 15 years, cost horizon: 10 years.
"""
import numpy as np
from common import DHAKA_T_MONTHLY, load_json
import fade_model as fm

WEEKS_LIFE = 15 * 52
WEEKS_COST = 10 * 52
H = np.arange(24) + 0.5                       # hour-of-day mid points
DRIVE = ((H >= 7) & (H < 11)) | ((H >= 14) & (H < 18))
DIURNAL_AMP = 4.0                             # K, assumed diurnal half-range around the monthly mean

_fit = load_json("fade_fit.json")
P_CAL0 = np.array(_fit["p_cal"]); P_CYC0 = np.array(_fit["p_cyc"])

BASE = dict(
    E_day=3.54, km_day=104.0, dT_amb=0.0,
    price_lfp=22000.0, price_la=12000.0, tariff=11.36, r=0.12, eta_charger=0.90,
    charger_lfp=6000.0, scrap_la=0.10, f_cal=1.0, f_cyc=1.0,
    N100=400.0, k_la=1.0, T2_la=10.0, eta_la=0.78, u_la=0.90, eta_dis_la=0.92, c_rate_ch_lfp=0.2,
)


def _arr(x, n):
    x = np.asarray(x, dtype=float)
    return np.broadcast_to(x, (n,)).copy() if x.ndim == 0 else x


def week_temps(w, dT_amb):
    month = int((w % 52) / 52 * 12)
    Tm = DHAKA_T_MONTHLY[month]
    return Tm + dT_amb[:, None] + DIURNAL_AMP * np.cos(2 * np.pi * (H[None, :] - 15) / 24)


def disc(w, r):
    return (1 + r) ** (-(w * 7 + 3.5) / 365.0)


def sim_lfp(E_nom, dod_max, strategy, n=None, p_cal=None, p_cyc=None, record=False, soc_fn=None, **kw):
    """strategy: 0 = uncontrolled (charge on arrival at 18:00, rest full overnight),
                 1 = scheduled (charge finishes at 07:00, rest at end-of-shift SOC).
    soc_fn: optional callable replacing the calendar SOC factor (1 + s1*SOC^s2); used only for sensitivity checks."""
    if n is None:
        n = max([np.size(E_nom), np.size(dod_max), np.size(strategy)] + [np.size(v) for v in kw.values()])
    P = {k: _arr(kw.get(k, v), n) for k, v in BASE.items()}
    E_nom = _arr(E_nom, n); dod_max = _arr(dod_max, n); strategy = _arr(strategy, n)
    pc = np.broadcast_to(P_CAL0 if p_cal is None else p_cal, (n, 5)).T
    py = np.broadcast_to(P_CYC0 if p_cyc is None else p_cyc, (n, 5)).T
    E_req = P["E_day"] / 0.985                       # energy drawn from the OCV source (ECM discharge losses)
    eta_rt = 0.975                                   # pack round-trip efficiency from the ECM (step 4)
    E_grid = P["E_day"] / (eta_rt * P["eta_charger"])
    dT_op = 4.3 * (4.0 / E_nom) ** 0.7               # operating temperature rise fitted to step-4 results
    Qc = np.zeros(n); Qy = np.zeros(n)
    cost = P["price_lfp"] * E_nom + P["charger_lfp"]
    energy_pv = np.zeros(n); n_repl = np.zeros(n); first_life = np.full(n, np.nan)
    infeasible = E_req / E_nom > dod_max              # cannot meet demand even when new
    traj = []
    for w in range(WEEKS_LIFE):
        soh = 1 - Qc - Qy
        dod = np.clip(E_req / (E_nom * soh), 0, 1.2)
        # end of life: 80 % capacity or demand no longer met within the DoD cap
        eol = (soh < 0.8) | (dod > dod_max)
        eol &= ~infeasible
        if eol.any():
            first_life = np.where(eol & np.isnan(first_life), w / 52, first_life)
            if w < WEEKS_COST:
                cost = cost + eol * P["price_lfp"] * E_nom * disc(w, P["r"])
                n_repl += eol
            Qc = np.where(eol, 0, Qc); Qy = np.where(eol, 0, Qy)
            soh = 1 - Qc - Qy
            dod = np.clip(E_req / (E_nom * soh), 0, 1.2)
        # daily SOC profile (hourly)
        t_ch = dod / P["c_rate_ch_lfp"]
        soc_end = 1 - dod
        soc = np.ones((n, 24))
        # driving: 07-11 lose half, 11-14 rest, 14-18 lose the other half
        frac = np.clip(np.where(H < 11, (H - 7) / 8, np.where(H < 14, 0.5, (H - 14 + 4) / 8)), 0, 1)
        day = (H >= 7) & (H < 18)
        soc[:, day] = 1 - dod[:, None] * frac[None, day]
        night = ~day
        hh = np.where(H >= 18, H - 18, H + 6)          # hours since 18:00
        # uncontrolled: charging from 18:00 for t_ch hours, then full
        ch_u = np.clip(hh[None, :] / np.maximum(t_ch[:, None], 1e-6), 0, 1)
        soc_u = soc_end[:, None] + dod[:, None] * ch_u
        # scheduled: idle at soc_end 18:00-23:00, then slow charge over the whole 23:00-07:00 off-peak window
        ch_s = np.clip((hh[None, :] - 5.0) / 8.0, 0, 1)
        soc_s = soc_end[:, None] + dod[:, None] * ch_s
        soc[:, night] = np.where(strategy[:, None] == 1, soc_s, soc_u)[:, night]
        Tamb = week_temps(w, P["dT_amb"])
        charging = night[None, :] & (soc < 0.999) & (soc > soc_end[:, None] + 1e-6)
        Tb = Tamb + dT_op[:, None] * (DRIVE[None, :] | charging)
        # day-averaged calendar stress factor (Arrhenius x SOC term), hourly resolution
        kc = (np.exp(pc[0])[:, None] * np.exp(-pc[1][:, None] / fm.R_GAS * (1 / (Tb + 273.15) - 1 / fm.T_REF))
              * ((1 + pc[2][:, None] * np.clip(soc, 0, 1) ** pc[3][:, None]) if soc_fn is None else soc_fn(np.clip(soc, 0, 1)))).mean(1)
        Qc = fm.step_state(Qc, kc * P["f_cal"], 7 * 24.0, pc[4])
        T_op = (Tb * DRIVE[None, :]).sum(1) / DRIVE.sum()
        Cm = np.maximum(0.5 * (P["c_rate_ch_lfp"] + P["E_day"] / 8 / E_nom), 0.2)  # clipped to calibration range
        ky = np.exp(py[0]) * np.exp(-py[1] / fm.R_GAS * (1 / (T_op + 273.15) - 1 / fm.T_REF)) * np.clip(1 + py[2] * (dod - 0.8), 1e-3, None) * np.exp(py[3] * (Cm - 1))
        Qy = fm.step_state(Qy, ky * P["f_cyc"], 7 * dod, py[4])
        if w < WEEKS_COST:
            dfac = disc(w, P["r"])
            cost = cost + 7 * E_grid * P["tariff"] * dfac
            energy_pv += 7 * P["E_day"] * dfac
        if w == WEEKS_COST - 1:
            soh_h = 1 - Qc - Qy
            salvage = np.clip((soh_h - 0.8) / 0.2, 0, 1) * P["price_lfp"] * E_nom * disc(WEEKS_COST, P["r"])
            cost = cost - salvage
        if record:
            traj.append(1 - Qc - Qy)
    lcos = np.where(infeasible, np.nan, cost / energy_pv)
    out = dict(lcos=lcos, cost_per_km=lcos * P["E_day"] / P["km_day"], first_life=np.where(np.isnan(first_life), 15.0, first_life),
               n_repl=n_repl, infeasible=infeasible, soh_end=1 - Qc - Qy)
    if record:
        out["traj"] = np.array(traj)
    return out


def sim_la(E_nom, n=None, record=False, **kw):
    if n is None:
        n = max([np.size(E_nom)] + [np.size(v) for v in kw.values()])
    P = {k: _arr(kw.get(k, v), n) for k, v in BASE.items()}
    E_nom = _arr(E_nom, n)
    D = np.zeros(n)
    cost = P["price_la"] * E_nom.copy()
    energy_pv = np.zeros(n); n_repl = np.zeros(n); first_life = np.full(n, np.nan)
    E_grid = P["E_day"] / (P["eta_la"] * P["eta_charger"])
    traj = []
    for w in range(WEEKS_LIFE):
        soh = 1 - 0.2 * D
        dod = P["E_day"] / (P["eta_dis_la"] * P["u_la"] * E_nom * soh)
        eol = (D >= 1) | (dod > 1.0)
        if eol.any():
            first_life = np.where(eol & np.isnan(first_life), w / 52, first_life)
            if w < WEEKS_COST:
                cost = cost + eol * P["price_la"] * E_nom * (1 - P["scrap_la"]) * disc(w, P["r"])
                n_repl += eol
            D = np.where(eol, 0, D)
            soh = 1 - 0.2 * D
            dod = P["E_day"] / (P["eta_dis_la"] * P["u_la"] * E_nom * soh)
        Tm = week_temps(w, P["dT_amb"])[:, DRIVE].mean(1) + 2.0
        AF = np.where(Tm > 25, 2 ** ((Tm - 25) / P["T2_la"]), 1.0)
        N = P["N100"] * np.clip(dod, 0.05, 1.0) ** (-P["k_la"])
        D = D + 7 * AF / N
        if w < WEEKS_COST:
            dfac = disc(w, P["r"])
            cost = cost + 7 * E_grid * P["tariff"] * dfac
            energy_pv += 7 * P["E_day"] * dfac
        if w == WEEKS_COST - 1:
            cost = cost - np.clip(1 - D, 0, 1) * P["price_la"] * E_nom * disc(WEEKS_COST, P["r"])
        if record:
            traj.append(1 - 0.2 * D)
    lcos = cost / energy_pv
    out = dict(lcos=lcos, cost_per_km=lcos * P["E_day"] / P["km_day"], first_life=np.where(np.isnan(first_life), 15.0, first_life),
               n_repl=n_repl)
    if record:
        out["traj"] = np.array(traj)
    return out
