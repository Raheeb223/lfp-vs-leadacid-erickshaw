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
    # prices (review 7, re-centred on the evidence): LFP 20,000 Tk/kWh = middle of three retail listings (16,600-22,900);
    # lead-acid 8,750 Tk/kWh = middle of the flooded ("water") set prices reported in Dhaka (Tk 45,000-60,000 per
    # 6 kWh set); LFP charger Tk 7,200 (retail listing Tk 7,190); lead-acid scrap credit in Tk per kWh of set
    # (absolute, not a fraction of price): Tk 80/kg x 26 kg/kWh (12 V 100 Ah deep-cycle battery of 31.2 kg, Canbat CDC100-12 datasheet) = 2,080 Tk/kWh
    price_lfp=20000.0, price_la=8750.0, tariff=11.36, r=0.12, eta_charger=0.90,
    charger_lfp=7200.0, scrap_la=2080.0, f_cal=1.0, f_cyc=1.0,
    # lead-acid: T2 = 25 K is the median doubling interval measured on the MIT batteries (s05c: 12-34 K)
    N100=400.0, k_la=1.0, T2_la=25.0, eta_la=0.78, u_la=0.90, eta_dis_la=0.92, c_rate_ch_lfp=0.2,
    # operating days per week (7 = every day of the year); upper SOC bound of the LFP pack (1 = full charge);
    # non-fade service-life cap of the LFP pack in years (inf = replacement by fade only)
    days=7.0, soc_max=1.0, life_cap=np.inf,
    # review-5 sensitivity options (defaults reproduce the base model exactly):
    # soc_mid  - first-stage target of the two-stage strategy, i.e. the lowest SOC at which the pack rests overnight
    # c_clip   - lower clip on the mean C-rate in the cycle term (0.2 = calibration domain; 0 = extrapolate with b2)
    # dT_solar - peak extra battery temperature from sun on the enclosure, 07:00-18:00, half-sine (K)
    # cap_true - real capacity as a fraction of the labelled capacity (relabelled cells); cost uses the label
    soc_mid=0.5, c_clip=0.2, dT_solar=0.0, cap_true=1.0,
    # review-7 sensitivity options (defaults reproduce the base model exactly):
    # mT_beta  - temperature-aware cell-quality multiplier: above 25 C every fade rate is scaled by
    #            clip(1 + mT_beta*(T - 25), 0.2, 1) (fitted to the Sadil ratios 1.61 at 25 C and 0.86 at 45 C: -0.0233/K)
    # salvage  - factor on the end-of-horizon residual value (1 = prorated value, 0 = no residual value)
    mT_beta=0.0, salvage=1.0,
    # review-8 sensitivity options (defaults reproduce the base model exactly): pack-level resistance
    # eta_dis_lfp - discharge efficiency of the LFP pack (ECM), eta_rt_lfp - round-trip efficiency (ECM),
    # dTop_f      - factor on the operating temperature rise (e.g. higher pack resistance)
    eta_dis_lfp=0.985, eta_rt_lfp=0.975, dTop_f=1.0,
    # extrapolation options (defaults reproduce the base model exactly): beyond x0_cal hours of virtual calendar time
    # or x0_cyc full equivalent cycles the loss continues linearly at its slope there (s22: conservative extrapolation
    # beyond the longest TUM tests, 21,241 h and about 10,600 FEC)
    x0_cal=np.inf, x0_cyc=np.inf,
)
SOLAR = np.where((H >= 7) & (H < 18), np.sin(np.pi * (H - 7) / 11), 0.0)   # daytime solar heating shape, peak 1
E_LFP_STD = 5.12     # 16S 100 Ah LFP pack (kWh)
E_LA_STD = 6.0       # five 12 V 100 Ah lead-acid batteries (kWh): the set size reported for Bangladeshi vehicles
SOC_RESERVE = 0.10   # lowest SOC the LFP pack may reach (BMS cut-off margin)
SOC_MID = 0.50       # first-stage target of the two-stage strategy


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
                 1 = scheduled (charge finishes at 07:00, rest at end-of-shift SOC),
                 2 = two-stage (charge on arrival to 50 % SOC, rest, then finish at 0.2C just before 07:00),
                 3 = scheduled with a rest floor (top up to soc_mid on arrival if below it, then as strategy 1).
    "Full" means the upper SOC bound soc_max (1.0 by default); the lowest allowed SOC is SOC_RESERVE, so the usable
    DoD is min(dod_max, soc_max - SOC_RESERVE).
    soc_fn: optional callable replacing the calendar SOC factor (1 + s1*SOC^s2); used only for sensitivity checks."""
    if n is None:
        n = max([np.size(E_nom), np.size(dod_max), np.size(strategy)] + [np.size(v) for v in kw.values()])
    P = {k: _arr(kw.get(k, v), n) for k, v in BASE.items()}
    E_lab = _arr(E_nom, n); strategy = _arr(strategy, n)
    E_nom = E_lab * P["cap_true"]                   # physical energy; prices and salvage use the labelled energy E_lab
    smax = np.clip(P["soc_max"], 0.2, 1.0)
    dod_max = np.minimum(_arr(dod_max, n), smax - SOC_RESERVE)
    days = P["days"]
    pc = np.broadcast_to(P_CAL0 if p_cal is None else p_cal, (n, 5)).T
    py = np.broadcast_to(P_CYC0 if p_cyc is None else p_cyc, (n, 5)).T
    E_req = P["E_day"] / P["eta_dis_lfp"]                      # energy drawn from the OCV source (ECM discharge losses)
    eta_rt = P["eta_rt_lfp"]                          # pack round-trip efficiency from the ECM (step 4)
    E_grid = P["E_day"] / (eta_rt * P["eta_charger"])
    dT_op = P["dTop_f"] * 4.3 * (4.0 / E_nom) ** 0.7              # operating temperature rise fitted to step-4 results
    Qc = np.zeros(n); Qy = np.zeros(n)
    cost = P["price_lfp"] * E_lab + P["charger_lfp"]
    energy_pv = np.zeros(n); n_repl = np.zeros(n); first_life = np.full(n, np.nan)
    w_start = np.zeros(n)                             # week in which the pack in service was installed
    infeasible = E_req / E_nom > dod_max              # cannot meet demand even when new
    traj = []
    frac = np.clip(np.where(H < 11, (H - 7) / 8, np.where(H < 14, 0.5, (H - 14 + 4) / 8)), 0, 1)
    day = (H >= 7) & (H < 18)
    night = ~day
    hh = np.where(H >= 18, H - 18, H + 6)              # hours since 18:00
    c = P["c_rate_ch_lfp"]
    for w in range(WEEKS_LIFE):
        soh = 1 - Qc - Qy
        dod = np.clip(E_req / (E_nom * soh), 0, 1.2)
        # end of life: 80 % capacity, demand no longer met within the usable SOC window, or (optional) a non-fade
        # service-life cap
        eol = (soh < 0.8) | (dod > dod_max) | ((w - w_start) / 52 >= P["life_cap"])
        eol &= ~infeasible
        if eol.any():
            first_life = np.where(eol & np.isnan(first_life), w / 52, first_life)
            if w < WEEKS_COST:
                cost = cost + eol * P["price_lfp"] * E_lab * disc(w, P["r"])
                n_repl += eol
            Qc = np.where(eol, 0, Qc); Qy = np.where(eol, 0, Qy); w_start = np.where(eol, w, w_start)
            soh = 1 - Qc - Qy
            dod = np.clip(E_req / (E_nom * soh), 0, 1.2)
        # daily SOC profile (hourly); driving: 07-11 lose half, 11-14 rest, 14-18 lose the other half
        t_ch = dod / c
        soc_end = smax - dod
        soc = np.ones((n, 24)) * smax[:, None]
        soc[:, day] = smax[:, None] - dod[:, None] * frac[None, day]
        # uncontrolled: charging from 18:00 for t_ch hours, then full
        ch_u = np.clip(hh[None, :] / np.maximum(t_ch[:, None], 1e-6), 0, 1)
        soc_u = soc_end[:, None] + dod[:, None] * ch_u
        # scheduled: idle at soc_end 18:00-23:00, then slow charge over the whole 23:00-07:00 off-peak window
        ch_s = np.clip((hh[None, :] - 5.0) / 8.0, 0, 1)
        soc_s = soc_end[:, None] + dod[:, None] * ch_s
        # two-stage: 0.2C to SOC_MID on arrival, rest, then 0.2C to full ending at 07:00 (13 h after 18:00)
        s1 = np.maximum(soc_end, np.minimum(P["soc_mid"], smax))
        t1 = (s1 - soc_end) / c; t2 = (smax - s1) / c
        soc_2 = (soc_end[:, None] + c[:, None] * np.clip(hh[None, :], 0, t1[:, None])
                 + c[:, None] * np.clip(hh[None, :] - (13 - t2[:, None]), 0, t2[:, None]))
        # scheduled with a rest floor (strategy 3): 0.2C top-up to soc_mid on arrival only if the pack is below it, rest,
        # then the same slow 23:00-07:00 charge as strategy 1 from the higher of soc_end and soc_mid
        soc_3 = np.where(hh[None, :] < 5.0, soc_end[:, None] + c[:, None] * np.clip(hh[None, :], 0, t1[:, None]),
                         s1[:, None] + (smax - s1)[:, None] * np.clip((hh[None, :] - 5.0) / 8.0, 0, 1))
        st = strategy[:, None]
        soc[:, night] = np.where(st == 1, soc_s, np.where(st == 2, soc_2, np.where(st == 3, soc_3, soc_u)))[:, night]
        Tamb = week_temps(w, P["dT_amb"])
        charging01 = night[None, :] & (soc < smax[:, None] - 0.001) & (soc > soc_end[:, None] + 1e-6)
        charging2 = night[None, :] & ((hh[None, :] < t1[:, None]) | (hh[None, :] >= 13 - t2[:, None]))
        charging3 = night[None, :] & ((hh[None, :] < t1[:, None]) | ((hh[None, :] >= 5.0) & (hh[None, :] < 13.0)))
        charging = np.where(st == 2, charging2, np.where(st == 3, charging3, charging01))
        Tb = Tamb + dT_op[:, None] * (DRIVE[None, :] | charging) + P["dT_solar"][:, None] * SOLAR[None, :]
        # day-averaged calendar stress factor (Arrhenius x SOC term), hourly resolution
        def gT(T_):                                    # temperature-aware multiplier (1 unless mT_beta != 0)
            T_ = np.asarray(T_, float); b = P["mT_beta"].reshape((-1,) + (1,) * (T_.ndim - 1))
            return np.where(T_ > 25, np.clip(1 + b * (T_ - 25), 0.2, 1.0), 1.0)
        def kcal(Tb_, soc_):
            return (np.exp(pc[0])[:, None] * np.exp(-pc[1][:, None] / fm.R_GAS * (1 / (Tb_ + 273.15) - 1 / fm.T_REF))
                    * ((1 + pc[2][:, None] * np.clip(soc_, 0, 1) ** pc[3][:, None]) if soc_fn is None else soc_fn(np.clip(soc_, 0, 1)))
                    * gT(Tb_)).mean(1)
        kc = kcal(Tb, soc)
        if np.any(days < 7):
            # rest days: the pack stands charged (at soc_max) at ambient temperature
            kc_idle = kcal(Tamb, np.broadcast_to(smax[:, None], (n, 24)))
            kc = (days * kc + (7 - days) * kc_idle) / 7
        Qc = fm.step_state_lin(Qc, kc * P["f_cal"], 7 * 24.0, pc[4], P["x0_cal"])
        T_op = (Tb * DRIVE[None, :]).sum(1) / DRIVE.sum()
        Cm = np.maximum(0.5 * (c + P["E_day"] / 8 / E_nom), P["c_clip"])  # clipped to calibration range by default
        ky = np.exp(py[0]) * np.exp(-py[1] / fm.R_GAS * (1 / (T_op + 273.15) - 1 / fm.T_REF)) * np.clip(1 + py[2] * (dod - 0.8), 1e-3, None) * np.exp(py[3] * (Cm - 1)) * gT(T_op)
        Qy = fm.step_state_lin(Qy, ky * P["f_cyc"], days * dod, py[4], P["x0_cyc"])
        if w < WEEKS_COST:
            dfac = disc(w, P["r"])
            cost = cost + days * E_grid * P["tariff"] * dfac
            energy_pv += days * P["E_day"] * dfac
        if w == WEEKS_COST - 1:
            soh_h = 1 - Qc - Qy
            salvage = P["salvage"] * np.clip((soh_h - 0.8) / 0.2, 0, 1) * P["price_lfp"] * E_lab * disc(WEEKS_COST, P["r"])
            cost = cost - salvage
        if record:
            traj.append(1 - Qc - Qy)
    lcos = np.where(infeasible, np.nan, cost / energy_pv)
    out = dict(lcos=lcos, cost_per_km=lcos * P["E_day"] / P["km_day"], first_life=np.where(np.isnan(first_life), 15.0, first_life),
               n_repl=n_repl, infeasible=infeasible, soh_end=1 - Qc - Qy, energy_pv=energy_pv)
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
                cost = cost + eol * np.maximum(P["price_la"] - P["scrap_la"], 0.0) * E_nom * disc(w, P["r"])
                n_repl += eol
            D = np.where(eol, 0, D)
            soh = 1 - 0.2 * D
            dod = P["E_day"] / (P["eta_dis_la"] * P["u_la"] * E_nom * soh)
        Tm = week_temps(w, P["dT_amb"])[:, DRIVE].mean(1) + 2.0 + P["dT_solar"] * SOLAR[DRIVE].mean()
        AF = np.where(Tm > 25, 2 ** ((Tm - 25) / P["T2_la"]), 1.0)
        N = P["N100"] * np.clip(dod, 0.05, 1.0) ** (-P["k_la"])
        D = D + P["days"] * AF / N
        if w < WEEKS_COST:
            dfac = disc(w, P["r"])
            cost = cost + P["days"] * E_grid * P["tariff"] * dfac
            energy_pv += P["days"] * P["E_day"] * dfac
        if w == WEEKS_COST - 1:
            cost = cost - P["salvage"] * np.clip(1 - D, 0, 1) * P["price_la"] * E_nom * disc(WEEKS_COST, P["r"])
        if record:
            traj.append(1 - 0.2 * D)
    lcos = cost / energy_pv
    out = dict(lcos=lcos, cost_per_km=lcos * P["E_day"] / P["km_day"], first_life=np.where(np.isnan(first_life), 15.0, first_life),
               n_repl=n_repl)
    if record:
        out["traj"] = np.array(traj)
    return out


def n100_for_life(target_y, E_la, n=None, lo=30.0, hi=30000.0, iters=28, **kw):
    """Smallest N100 (per sample) at which a lead-acid set of size E_la reaches the target first life (years), all other
    lead-acid inputs as given in kw. Bisection on log(N100); life is monotone in N100."""
    target_y = np.asarray(target_y, float)
    if n is None:
        n = max([np.size(target_y), np.size(E_la)] + [np.size(v) for v in kw.values()])
    a = np.full(n, np.log(lo)); b = np.full(n, np.log(hi))
    for _ in range(iters):
        m = 0.5 * (a + b)
        ok = sim_la(E_la, n=n, N100=np.exp(m), **kw)["first_life"] >= target_y
        b = np.where(ok, m, b); a = np.where(ok, a, m)
    return np.exp(b)
