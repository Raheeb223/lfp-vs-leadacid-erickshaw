"""Step 21: data-driven assessment of the duty-cycle assumption from the measured current log.

Question answered: does the physics-based synthetic duty cycle misrepresent the measured current pattern in a way that
changes LFP life, LCOS or the break-even set life? The measured log (72 min, 1 Hz, one vehicle, battery current only)
is the only empirical input. The method is standard in driving-cycle construction: K-means clustering of operating
regimes, a Markov chain of regime transitions and Monte Carlo generation of alternative profiles, followed by a
statistical comparison with the measured log and propagation through the existing battery and cost models.

What it cannot do: reconstruct speed, distance, route, load, temperature or a full day's energy. Generated profiles are
statistical resamplings of 72 minutes of one vehicle; they are never field measurements.

Inputs : data/own_rickshaw/normal_operation_current_1hz.csv (Normal Operation run only), data/processed/rickshaw_cycle_1h.csv
Outputs: results/duty_ml.json, results/duty_ml_validation.csv, paper/figs/fig_duty_ml.{pdf,png}, paper/figs/fig_duty_ml_life.{pdf,png}
"""
import os, csv, json, time
import numpy as np, pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import sklearn, scipy
from common import ROOT, PROC, SEED, save_json, savefig, plt, C
from packsim import simulate_day
from lifesim import sim_lfp, sim_la, BASE, E_LFP_STD, E_LA_STD

T0 = time.time()
rng = np.random.default_rng(SEED)
V_SYS = 48.0            # assumed system voltage, as in step 4d (no voltage channel)
I_OFF = 0.85            # motor-off threshold used in step 4d
I_HIGH = 20.0           # high-current event: above 20 A (0.2C of a 100 Ah pack)
SHIFT_S = 8 * 3600
K_RANGE = range(2, 9)
BLOCK_S = 120           # block length of the moving-block bootstrap (s), > integrated autocorrelation time (checked below)
R_VAL, R_SIM = 500, 200 # generated realisations: validation (72 min each) and battery simulation (8 h each)
M_FIELD = 1.76          # survey-anchored multiplier (Section 3.6)

# ====================================================================== A. load and preprocess
path = os.path.join(ROOT, "data", "own_rickshaw", "normal_operation_current_1hz.csv")
rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
t = np.array([float(r["time_s"]) for r in rows]); I = np.array([float(r["current_A"]) for r in rows])
Icorr = np.array([float(r["corrected_current_A"]) for r in rows])
n = len(I)
pre = dict(n=n, duration_min=n / 60, missing=int(np.isnan(I).sum()), negative=int((I < 0).sum()),
           time_gaps=int((np.diff(t) != 1).sum()), corrected_differs=int((np.abs(I - Icorr) > 1e-9).sum()))
# Hampel filter (11-s window, 6 scaled MADs) to flag isolated spikes
s = pd.Series(I); med = s.rolling(11, center=True, min_periods=1).median()
mad = (s - med).abs().rolling(11, center=True, min_periods=1).median() * 1.4826
spike = ((s - med).abs() > 6 * np.maximum(mad, 0.5)).values
pre.update(hampel_spikes=int(spike.sum()), idle_frac=float((I <= I_OFF).mean()),
           p50=float(np.median(I)), p95=float(np.percentile(I, 95)), max=float(I.max()))


def runs(mask):
    e = np.diff(np.r_[0, mask.astype(int), 0]); return np.where(e == -1)[0] - np.where(e == 1)[0]


def acf(x, lags):
    x = np.asarray(x, float) - np.mean(x); v = np.dot(x, x)
    return np.array([np.dot(x[:-L], x[L:]) / v if L > 0 else 1.0 for L in lags])


lags_all = np.arange(0, 301)
acf_meas = acf(I, lags_all)
# integrated autocorrelation time (initial positive sequence) and effective sample size
pos = acf_meas[1:]; cut = np.argmax(pos <= 0) if (pos <= 0).any() else len(pos)
tau_int = 1 + 2 * pos[:cut].sum()
pre.update(high_events=int(len(runs(I > I_HIGH))), acf_lag1=float(acf_meas[1]), acf_lag10=float(acf_meas[10]),
           acf_lag60=float(acf_meas[60]), tau_int_s=float(tau_int), n_eff=float(n / tau_int))
# stationarity: six 12-min blocks (means and Kruskal-Wallis on block membership, with the caveat of dependence)
blocks = np.array_split(I, 6)
pre.update(block_means=[float(b.mean()) for b in blocks], block_idle=[float((b <= I_OFF).mean()) for b in blocks],
           kw_p_blocks_naive=float(stats.kruskal(*blocks).pvalue))
print("preprocess:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in pre.items() if not isinstance(v, list)})

# ====================================================================== B. K-means regimes (1-D: current level)
X = I.reshape(-1, 1)
kdiag = []
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
    lab = km.labels_
    kdiag.append(dict(k=k, inertia=float(km.inertia_), silhouette=float(silhouette_score(X, lab)),
                      davies_bouldin=float(davies_bouldin_score(X, lab)), calinski=float(calinski_harabasz_score(X, lab)),
                      min_share=float(np.bincount(lab).min() / n)))
kdiag = pd.DataFrame(kdiag)
print(kdiag.round(3).to_string(index=False))
# rule fixed before looking at the downstream results: the question needs at least three current levels (off, low,
# high), so k is the silhouette maximum over k >= 3 with every cluster holding at least 2% of the samples;
# k = 3..5 are carried through as a sensitivity check
cand = kdiag[(kdiag.k >= 3) & (kdiag.min_share >= 0.02)]
K_MAIN = int(cand.loc[cand.silhouette.idxmax(), "k"])
K_SENS = [k for k in (3, 4, 5) if k != K_MAIN] + [K_MAIN]


def fit_regimes(k, x=I):
    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(x.reshape(-1, 1))
    order = np.argsort(km.cluster_centers_.ravel())           # relabel by increasing current
    remap = np.empty(k, int); remap[order] = np.arange(k)
    return remap[km.labels_], km.cluster_centers_.ravel()[order]


lab, cent = fit_regimes(K_MAIN)
reg = pd.DataFrame(dict(regime=np.arange(K_MAIN), centroid_A=cent,
                        share=[float((lab == j).mean()) for j in range(K_MAIN)],
                        I_min=[float(I[lab == j].min()) for j in range(K_MAIN)], I_max=[float(I[lab == j].max()) for j in range(K_MAIN)],
                        mean_run_s=[float(runs(lab == j).mean()) for j in range(K_MAIN)],
                        charge_share=[float(I[lab == j].sum() / I.sum()) for j in range(K_MAIN)]))
print(reg.round(3).to_string(index=False))

# ====================================================================== C. Markov chain


def trans_counts(seq, k, order=1):
    if order == 0:
        return np.bincount(seq, minlength=k).astype(float)
    idx = np.zeros(len(seq) - order, int)
    for o in range(order):
        idx = idx * k + seq[o:len(seq) - order + o]
    N = np.zeros((k ** order, k))
    np.add.at(N, (idx, seq[order:]), 1)
    return N


def loglik(N):
    N = np.atleast_2d(N); P = N / np.maximum(N.sum(1, keepdims=True), 1)
    return float(np.sum(N[N > 0] * np.log(P[N > 0])))


order_tab = []
for o in (0, 1, 2, 3):
    N = trans_counts(lab, K_MAIN, o)
    ll = loglik(N if o else N[None, :]); npar = (K_MAIN ** o) * (K_MAIN - 1)
    m = n - o
    order_tab.append(dict(order=o, loglik=ll, n_par=npar, bic=-2 * ll + npar * np.log(m), aic=-2 * ll + 2 * npar,
                          bic_neff=-2 * ll / tau_int + npar * np.log(n / tau_int)))
order_tab = pd.DataFrame(order_tab)
print(order_tab.round(1).to_string(index=False))
N1 = trans_counts(lab, K_MAIN, 1); P1 = N1 / N1.sum(1, keepdims=True)
# homogeneity of the transition matrix between the two halves (Anderson-Goodman chi-square; assumes independent
# transitions, so it is indicative only)
h = n // 2
Na, Nb = trans_counts(lab[:h], K_MAIN), trans_counts(lab[h:], K_MAIN)
chi2 = 0.0; dof = 0
for i in range(K_MAIN):
    tab = np.vstack([Na[i], Nb[i]]); keep = tab.sum(0) > 0
    if keep.sum() > 1 and (tab.sum(1) > 0).all():
        r = stats.chi2_contingency(tab[:, keep], correction=False); chi2 += r[0]; dof += r[2]
p_homog = float(stats.chi2.sf(chi2, dof))
# dwell times: geometric (first-order Markov) against observed
dwell = {}
for j in range(K_MAIN):
    d = runs(lab == j); pgeo = 1 - P1[j, j]
    dwell[j] = dict(n_runs=int(len(d)), mean_s=float(d.mean()), median_s=float(np.median(d)), geo_mean_s=float(1 / pgeo),
                    ks_geo=float(stats.kstest(d, stats.geom(pgeo).cdf).statistic))


def mbb_index(m, L, rng):
    """moving-block bootstrap index of length m with blocks of length L"""
    starts = rng.integers(0, m - L + 1, size=int(np.ceil(m / L)))
    return np.concatenate([np.arange(s0, s0 + L) for s0 in starts])[:m]


P_boot = []
for b in range(1000):
    ii = mbb_index(n, BLOCK_S, rng); sq = lab[ii]
    Nb_ = trans_counts(sq, K_MAIN); ok = Nb_.sum(1) > 0
    Pb = np.where(ok[:, None], Nb_ / np.maximum(Nb_.sum(1, keepdims=True), 1), P1)
    P_boot.append(Pb)
P_boot = np.array(P_boot)
P_lo, P_hi = np.percentile(P_boot, 2.5, axis=0), np.percentile(P_boot, 97.5, axis=0)
print("P1:\n", np.round(P1, 3), "\nhomogeneity p =", round(p_homog, 4))

# ====================================================================== D. generators
# runs of the measured regime sequence (state, start, length) for the semi-Markov segment model
e = np.r_[0, np.where(np.diff(lab) != 0)[0] + 1, n]
RUNS = [(int(lab[a]), int(a), int(b - a)) for a, b in zip(e[:-1], e[1:])]


def gen_markov(Lsec, rng, labels=lab, k=K_MAIN, x=I):
    """Model A: first-order Markov chain on 1-s regimes; current drawn i.i.d. from the measured values of each regime;
    transition matrix re-estimated on a moving-block bootstrap resample of the log (parameter uncertainty)."""
    ii = mbb_index(len(labels), BLOCK_S, rng)
    Nb_ = trans_counts(labels[ii], k); P = np.where(Nb_.sum(1, keepdims=True) > 0, Nb_ / np.maximum(Nb_.sum(1, keepdims=True), 1), np.eye(k))
    pools = [x[labels == j] for j in range(k)]
    cum = np.cumsum(P, 1); st = np.empty(Lsec, int); st[0] = labels[rng.integers(len(labels))]
    u = rng.random(Lsec)
    for i in range(1, Lsec):
        st[i] = min(np.searchsorted(cum[st[i - 1]], u[i]), k - 1)
    out = np.empty(Lsec)
    for j in range(k):
        m = st == j
        if m.any():
            out[m] = rng.choice(pools[j], m.sum())
    return out, st


def gen_semimarkov(Lsec, rng, labels=lab, k=K_MAIN, x=I):
    """Model B: semi-Markov segment model. The sequence of regime runs follows the embedded jump chain estimated from
    the observed run sequence; each run is an observed run of that regime (its actual current values and duration),
    so within-run autocorrelation and the dwell-time distribution are kept. Run statistics are re-estimated on a
    bootstrap resample of the runs (parameter uncertainty)."""
    e_ = np.r_[0, np.where(np.diff(labels) != 0)[0] + 1, len(labels)]
    rr = [(int(labels[a]), int(a), int(b - a)) for a, b in zip(e_[:-1], e_[1:])]
    states = np.array([r[0] for r in rr])
    J = np.zeros((k, k)); np.add.at(J, (states[:-1], states[1:]), 1)
    # bootstrap of transitions between runs
    pairs = np.c_[states[:-1], states[1:]]; pb = pairs[rng.integers(0, len(pairs), len(pairs))]
    Jb = np.zeros((k, k)); np.add.at(Jb, (pb[:, 0], pb[:, 1]), 1)
    Jb = np.where(Jb.sum(1, keepdims=True) > 0, Jb, J)
    Pj = Jb / Jb.sum(1, keepdims=True)
    by_state = {j: [r for r in rr if r[0] == j] for j in range(k)}
    out = []; s_ = []; st = int(states[rng.integers(len(states))]); tot = 0
    while tot < Lsec:
        r = by_state[st][rng.integers(len(by_state[st]))]
        seg = x[r[1]:r[1] + r[2]]; out.append(seg); s_.append(np.full(r[2], st)); tot += r[2]
        st = int(rng.choice(k, p=Pj[st]))
    return np.concatenate(out)[:Lsec], np.concatenate(s_)[:Lsec]


# ====================================================================== E. statistical comparison
PCTS = (5, 25, 50, 75, 95, 99)


def metrics(x, labels_of=None, k=K_MAIN, cents=None):
    x = np.asarray(x, float)
    m = dict(mean=x.mean(), rms=np.sqrt((x ** 2).mean()), median=np.median(x), std=x.std(), peak=x.max(),
             idle_frac=(x <= I_OFF).mean(), high_events_per_h=len(runs(x > I_HIGH)) / (len(x) / 3600),
             Ah_per_h=x.sum() / len(x), rms_over_mean=np.sqrt((x ** 2).mean()) / max(x.mean(), 1e-9))
    for p in PCTS:
        m[f"p{p}"] = np.percentile(x, p)
    a = acf(x, [1, 5, 10, 30, 60])
    for L, v in zip([1, 5, 10, 30, 60], a):
        m[f"acf{L}"] = v
    # regime occupancy by nearest measured centroid (same rule for every profile)
    cents = cent if cents is None else cents
    nearest = np.argmin(np.abs(x[:, None] - cents[None, :]), 1)
    for j in range(len(cents)):
        m[f"occ{j}"] = (nearest == j).mean()
    m["ks_vs_meas"] = stats.ks_2samp(x, I).statistic
    m["w1_vs_meas"] = stats.wasserstein_distance(x, I)
    return {kk: float(v) for kk, v in m.items()}


m_meas = metrics(I)
syn = pd.read_csv(os.path.join(PROC, "rickshaw_cycle_1h.csv"))
I_syn = syn.P_batt_W.values / V_SYS
m_syn = metrics(I_syn)
# reference spread of the measured process itself: moving-block bootstrap of the log (same length)
boot_meas = pd.DataFrame([metrics(I[mbb_index(n, BLOCK_S, rng)]) for _ in range(R_VAL)])
genA = pd.DataFrame([metrics(gen_markov(n, rng)[0]) for _ in range(R_VAL)])
genB = pd.DataFrame([metrics(gen_semimarkov(n, rng)[0]) for _ in range(R_VAL)])


def band(df, kk):
    return float(np.percentile(df[kk], 2.5)), float(np.median(df[kk])), float(np.percentile(df[kk], 97.5))


val_rows = []
for kk in m_meas:
    if kk in ("ks_vs_meas", "w1_vs_meas"):
        continue
    r = dict(metric=kk, measured=m_meas[kk], synthetic_physics=m_syn[kk])
    for tag, df in (("boot_meas", boot_meas), ("markov", genA), ("semimarkov", genB)):
        lo, md, hi = band(df, kk); r.update({f"{tag}_lo": lo, f"{tag}_med": md, f"{tag}_hi": hi})
        if tag != "boot_meas":
            r[f"{tag}_covers"] = bool(lo <= m_meas[kk] <= hi)
    r["synthetic_in_boot_band"] = bool(r["boot_meas_lo"] <= m_syn[kk] <= r["boot_meas_hi"])
    val_rows.append(r)
val = pd.DataFrame(val_rows)
val.to_csv(os.path.join(ROOT, "results", "duty_ml_validation.csv"), index=False)
# distribution distance against the measured log, judged against the distance between the log and its own block
# bootstrap resamples (a reference for "same process"; KS p-values are invalid for autocorrelated 1-s data)
ks_ref = boot_meas.ks_vs_meas.values
dist = dict(ks_ref_p95=float(np.percentile(ks_ref, 95)), ks_ref_med=float(np.median(ks_ref)),
            ks_markov_med=float(genA.ks_vs_meas.median()), ks_semimarkov_med=float(genB.ks_vs_meas.median()),
            ks_synthetic=m_syn["ks_vs_meas"],
            share_markov_within_ref=float((genA.ks_vs_meas <= np.percentile(ks_ref, 95)).mean()),
            share_semimarkov_within_ref=float((genB.ks_vs_meas <= np.percentile(ks_ref, 95)).mean()),
            w1_ref_p95=float(np.percentile(boot_meas.w1_vs_meas, 95)), w1_synthetic=m_syn["w1_vs_meas"],
            w1_markov_med=float(genA.w1_vs_meas.median()), w1_semimarkov_med=float(genB.w1_vs_meas.median()))
coverA = int(val.markov_covers.sum()); coverB = int(val.semimarkov_covers.sum())
GEN_MAIN = "semimarkov" if coverB >= coverA else "markov"
gen_main = gen_semimarkov if GEN_MAIN == "semimarkov" else gen_markov
print(val[["metric", "measured", "synthetic_physics", "markov_med", "markov_covers", "semimarkov_med", "semimarkov_covers"]].round(3).to_string(index=False))
print("distances:", {k: round(v, 3) for k, v in dist.items()}, "covers A/B", coverA, coverB, "->", GEN_MAIN)

# ====================================================================== F. propagation through the battery models
# LFP pack and lead-acid set as in the paper (5.12 / 6.0 kWh). Each 8-h profile gives battery power P = 48 V x I.
# Pack-model outputs are applied as ratios to the synthetic cycle's values, so that the synthetic cycle reproduces the
# published base case exactly: eta_dis_lfp, eta_rt_lfp (efficiencies) and dTop_f (operating temperature rise).
ref = simulate_day(np.tile(syn.P_batt_W.values, 8), E_LFP_STD)


def pack_factors(Pw):
    r = simulate_day(Pw, E_LFP_STD)
    return dict(eta_dis_lfp=BASE["eta_dis_lfp"] * r["eta_dis"] / ref["eta_dis"],
                eta_rt_lfp=BASE["eta_rt_lfp"] * r["eta_rt"] / ref["eta_rt"],
                dTop_f=r["dT_max"] / ref["dT_max"], Cmax=r["Cmax"], dod=r["dod"], E_day=r["Eout_Wh"] / 1000,
                eta_rt_raw=r["eta_rt"], dT_raw=r["dT_max"])


NF = np.geomspace(25, 40000, 1500)


def be_months(lcos_target, la_kw, E_la=E_LA_STD):
    o = sim_la(np.full(NF.size, E_la), N100=NF, **la_kw)
    ok = o["lcos"] <= lcos_target
    i = int(np.argmax(ok))
    return float(12 * o["first_life"][i]) if ok.any() and o["first_life"][i] < 15 else float("nan")


def run_case(kw_list, label, sized=False):
    """kw_list: one dict of model inputs per profile (E_day, eta_dis_lfp, eta_rt_lfp, dTop_f). Vectorised LFP runs.
    sized=True: both packs scaled in proportion to the profile's daily energy (the rule of the Monte Carlo), so that
    the design DoD and the C-rates are unchanged; pack-model factors must then come from the energy-normalised profile,
    because a pack scaled with the energy sees the same per-kWh power trace."""
    R = len(kw_list)
    arr = {k: np.array([d[k] for d in kw_list]) for k in ("E_day", "eta_dis_lfp", "eta_rt_lfp", "dTop_f")}
    ks = arr["E_day"] / BASE["E_day"] if sized else np.ones(R)
    E_lfp, E_la = E_LFP_STD * ks, E_LA_STD * ks
    lfp = {}
    for tag, extra in (("nom_U", dict(strategy=0)), ("nom_S", dict(strategy=1)),
                       ("svy_U", dict(strategy=0, f=M_FIELD)), ("svy_S", dict(strategy=1, f=M_FIELD)),
                       ("svc3_S", dict(strategy=1, life_cap=3.0))):
        f = extra.get("f", 1.0); kw = dict(arr, f_cal=np.full(R, f), f_cyc=np.full(R, f))
        if "life_cap" in extra:
            kw["life_cap"] = np.full(R, extra["life_cap"])
        lfp[tag] = sim_lfp(E_lfp, 0.9, extra["strategy"], n=R, **kw)
    la = sim_la(E_la, n=R, E_day=arr["E_day"])
    be_svy = [be_months(lfp["svy_S"]["lcos"][i], dict(E_day=arr["E_day"][i]), E_la[i]) for i in range(R)]
    be_svc = [be_months(lfp["svc3_S"]["lcos"][i], dict(E_day=arr["E_day"][i]), E_la[i]) for i in range(R)]
    res = dict(label=label, R=R, sized=bool(sized), E_day=arr["E_day"], dTop_f=arr["dTop_f"], eta_rt=arr["eta_rt_lfp"],
               life_nom_S=lfp["nom_S"]["first_life"], life_svy_S=lfp["svy_S"]["first_life"],
               life_svy_U=lfp["svy_U"]["first_life"],
               gain_svy=lfp["svy_S"]["first_life"] / lfp["svy_U"]["first_life"] - 1,
               gain_nom=lfp["nom_S"]["first_life"] / lfp["nom_U"]["first_life"] - 1,
               lcos_svy_S=lfp["svy_S"]["lcos"], lcos_la=la["lcos"], life_la_mo=12 * la["first_life"],
               ratio_lcos=lfp["svy_S"]["lcos"] / la["lcos"], be_svy=np.array(be_svy), be_svc3=np.array(be_svc))
    return res


def summarise(res):
    out = dict(label=res["label"], R=res["R"])
    for k, v in res.items():
        if isinstance(v, np.ndarray):
            v = v[np.isfinite(v)]
            out[k] = dict(median=float(np.median(v)), lo95=float(np.percentile(v, 2.5)), hi95=float(np.percentile(v, 97.5)),
                          min=float(v.min()), max=float(v.max()))
    return out


# reference: the physics-based synthetic cycle (one profile)
syn_f = pack_factors(np.tile(syn.P_batt_W.values, 8))
case_syn = run_case([dict(E_day=BASE["E_day"], eta_dis_lfp=syn_f["eta_dis_lfp"], eta_rt_lfp=syn_f["eta_rt_lfp"],
                          dTop_f=syn_f["dTop_f"])], "physics synthetic")
# measured log repeated over 8 h (energy as measured at 48 V)
meas_f = pack_factors(V_SYS * np.resize(I, SHIFT_S))

profiles = [gen_main(SHIFT_S, rng)[0] for _ in range(R_SIM)]
fac_raw = [pack_factors(V_SYS * x) for x in profiles]                       # energy as generated at 48 V
E_gen = np.array([f["E_day"] for f in fac_raw])
fac_norm = [pack_factors(V_SYS * x * BASE["E_day"] / f["E_day"]) for x, f in zip(profiles, fac_raw)]   # shape only
# (1) shape only: every profile normalised to the base 3.54 kWh/day
c_shape = run_case([dict(E_day=BASE["E_day"], eta_dis_lfp=f["eta_dis_lfp"], eta_rt_lfp=f["eta_rt_lfp"], dTop_f=f["dTop_f"]) for f in fac_norm],
                   "ML profiles, energy normalised to 3.54 kWh (shape effect only)")
# (2) energy only: synthetic shape, daily energy of each generated profile (48 V)
c_energy = run_case([dict(E_day=E, eta_dis_lfp=syn_f["eta_dis_lfp"], eta_rt_lfp=syn_f["eta_rt_lfp"], dTop_f=syn_f["dTop_f"]) for E in E_gen],
                    "synthetic shape, energy of each ML profile (energy effect only)")
# (3) both: generated shape and energy at 48 V
c_both = run_case([dict(E_day=f["E_day"], eta_dis_lfp=f["eta_dis_lfp"], eta_rt_lfp=f["eta_rt_lfp"], dTop_f=f["dTop_f"]) for f in fac_raw],
                  "ML profiles as generated at 48 V (shape and energy)")
# (4) energy only, packs sized to demand; (5) shape and energy, packs sized to demand (the Monte Carlo rule)
c_energy_sz = run_case([dict(E_day=E, eta_dis_lfp=syn_f["eta_dis_lfp"], eta_rt_lfp=syn_f["eta_rt_lfp"], dTop_f=syn_f["dTop_f"]) for E in E_gen],
                       "synthetic shape, energy of each ML profile, packs sized to demand", sized=True)
c_both_sz = run_case([dict(E_day=fr_["E_day"], eta_dis_lfp=fn_["eta_dis_lfp"], eta_rt_lfp=fn_["eta_rt_lfp"], dTop_f=fn_["dTop_f"]) for fr_, fn_ in zip(fac_raw, fac_norm)],
                     "ML profiles, shape and energy, packs sized to demand", sized=True)
np.savez(os.path.join(ROOT, "results", "duty_ml_profiles.npz"), E_day=E_gen,
         eta_rt_raw=np.array([f["eta_rt_raw"] for f in fac_raw]), dT_raw=np.array([f["dT_raw"] for f in fac_raw]),
         Cmax_raw=np.array([f["Cmax"] for f in fac_raw]), dTop_f_norm=np.array([f["dTop_f"] for f in fac_norm]),
         eta_rt_norm=np.array([f["eta_rt_raw"] for f in fac_norm]),
         life_svy_S_sized=c_both_sz["life_svy_S"], be_svy_sized=c_both_sz["be_svy"], be_svc3_sized=c_both_sz["be_svc3"],
         life_svy_S_fixed=c_both["life_svy_S"], be_svy_fixed=c_both["be_svy"])
# central (representative) profile: the generated profile whose daily energy is closest to the median
i_c = int(np.argmin(np.abs(E_gen - np.median(E_gen))))
c_central = run_case([dict(E_day=fac_raw[i_c]["E_day"], eta_dis_lfp=fac_norm[i_c]["eta_dis_lfp"], eta_rt_lfp=fac_norm[i_c]["eta_rt_lfp"],
                           dTop_f=fac_norm[i_c]["dTop_f"])], "central ML profile (median energy), packs sized to demand", sized=True)

# sensitivity: number of regimes (k = 3..5) and spike removal, shape-only and as generated, 60 profiles each
sens = {}
for k in sorted(set(K_SENS)):
    lab_k, _ = fit_regimes(k)
    pr = [gen_semimarkov(SHIFT_S, rng, labels=lab_k, k=k)[0] if GEN_MAIN == "semimarkov" else gen_markov(SHIFT_S, rng, labels=lab_k, k=k)[0]
          for _ in range(60)]
    fr = [pack_factors(V_SYS * x) for x in pr]
    fn = [pack_factors(V_SYS * x * BASE["E_day"] / f["E_day"]) for x, f in zip(pr, fr)]
    sens[f"k{k}_shape"] = summarise(run_case([dict(E_day=BASE["E_day"], eta_dis_lfp=f["eta_dis_lfp"], eta_rt_lfp=f["eta_rt_lfp"], dTop_f=f["dTop_f"]) for f in fn], f"k={k}, shape only"))
    sens[f"k{k}_sized"] = summarise(run_case([dict(E_day=a_["E_day"], eta_dis_lfp=b_["eta_dis_lfp"], eta_rt_lfp=b_["eta_rt_lfp"], dTop_f=b_["dTop_f"]) for a_, b_ in zip(fr, fn)], f"k={k}, packs sized to demand", sized=True))
I_clean = np.where(spike, med.values, I)
lab_c, _ = fit_regimes(K_MAIN, I_clean)
pr = [gen_main(SHIFT_S, rng, labels=lab_c, x=I_clean)[0] for _ in range(60)]
Ep = [V_SYS * x.mean() * SHIFT_S / 3.6e6 for x in pr]
fn = [pack_factors(V_SYS * x * BASE["E_day"] / e_) for x, e_ in zip(pr, Ep)]
sens["despiked_sized"] = summarise(run_case([dict(E_day=e_, eta_dis_lfp=b_["eta_dis_lfp"], eta_rt_lfp=b_["eta_rt_lfp"], dTop_f=b_["dTop_f"]) for e_, b_ in zip(Ep, fn)], "spikes replaced by rolling median, packs sized to demand", sized=True))
# the other generator as a check
other = gen_markov if GEN_MAIN == "semimarkov" else gen_semimarkov
pr = [other(SHIFT_S, rng)[0] for _ in range(60)]
Ep = [V_SYS * x.mean() * SHIFT_S / 3.6e6 for x in pr]
fn = [pack_factors(V_SYS * x * BASE["E_day"] / e_) for x, e_ in zip(pr, Ep)]
sens["other_generator_sized"] = summarise(run_case([dict(E_day=e_, eta_dis_lfp=b_["eta_dis_lfp"], eta_rt_lfp=b_["eta_rt_lfp"], dTop_f=b_["dTop_f"]) for e_, b_ in zip(Ep, fn)], "other generator, packs sized to demand", sized=True))

cases = {c["label"]: summarise(c) for c in (case_syn, c_central, c_shape, c_energy, c_both, c_energy_sz, c_both_sz)}
for lab_, c in cases.items():
    print(f"{lab_[:60]:60s} life_svy_S {c['life_svy_S']['median']:.2f} ({c['life_svy_S']['lo95']:.2f}-{c['life_svy_S']['hi95']:.2f})"
          f"  be_svy {c['be_svy']['median']:.1f} ({c['be_svy']['lo95']:.1f}-{c['be_svy']['hi95']:.1f})"
          f"  be_svc3 {c['be_svc3']['median']:.1f}  ratio {c['ratio_lcos']['median']:.3f}  E {c['E_day']['median']:.2f}")
for k, c in sens.items():
    print(f"sens {k:22s} life_svy_S {c['life_svy_S']['median']:.2f}  be_svy {c['be_svy']['median']:.1f} ({c['be_svy']['lo95']:.1f}-{c['be_svy']['hi95']:.1f})  E {c['E_day']['median']:.2f}")

gen_pack = pd.DataFrame(fac_raw)
save_json(dict(
    note=("Generated profiles are statistical resamplings of one 72-min log of one vehicle; they are not field "
          "measurements and cannot represent other drivers, routes, loads, seasons or a full working day."),
    settings=dict(seed=SEED, V_sys=V_SYS, I_off=I_OFF, I_high=I_HIGH, block_s=BLOCK_S, R_val=R_VAL, R_sim=R_SIM,
                  shift_s=SHIFT_S, fs_Hz=1, k_range=list(K_RANGE), k_main=K_MAIN, generator=GEN_MAIN,
                  kmeans=dict(n_init=20, random_state=SEED, features="1-s battery current (A)"),
                  versions=dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, pandas=pd.__version__)),
    preprocess=pre, k_diagnostics=kdiag.to_dict("records"), regimes=reg.to_dict("records"),
    markov=dict(P1=P1.tolist(), P_lo=P_lo.tolist(), P_hi=P_hi.tolist(), counts=N1.tolist(), order_selection=order_tab.to_dict("records"),
                homogeneity_chi2=float(chi2), homogeneity_dof=int(dof), homogeneity_p=p_homog, dwell=dwell,
                n_runs=len(RUNS)),
    validation=dict(measured=m_meas, synthetic=m_syn, covers_markov=coverA, covers_semimarkov=coverB, n_metrics=len(val), distances=dist),
    pack_reference_synthetic=syn_f, pack_measured_repeated=meas_f,
    pack_generated=dict(E_day=summarise(dict(label="", R=0, x=E_gen))["x"], dTop_f=summarise(dict(label="", R=0, x=gen_pack.dTop_f.values))["x"],
                        Cmax=summarise(dict(label="", R=0, x=gen_pack.Cmax.values))["x"], eta_rt=summarise(dict(label="", R=0, x=gen_pack.eta_rt_raw.values))["x"],
                        dod=summarise(dict(label="", R=0, x=gen_pack.dod.values))["x"]),
    cases=cases, sensitivity=sens, runtime_s=time.time() - T0), "duty_ml.json")

# ====================================================================== G. figures
fig, ax = plt.subplots(2, 3, figsize=(7.2, 5.0))
cols = plt.cm.viridis(np.linspace(0.05, 0.9, K_MAIN))
w = 1200; tt = np.arange(w) / 60
a = ax[0, 0]
a.plot(tt, I[:w], color="0.6", lw=0.4)
for j in range(K_MAIN):
    m = lab[:w] == j; a.scatter(tt[m], I[:w][m], s=1.2, color=cols[j], label=f"R{j} ({cent[j]:.1f} A)")
a.set_xlabel("Time (min)", labelpad=1); a.set_ylabel("Battery current (A)"); a.set_title("(a) Measured log, regimes (first 20 min)", fontsize=7)
a.legend(frameon=False, fontsize=5, markerscale=3, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, columnspacing=0.6, handletextpad=0.2)
a = ax[0, 1]
a.plot(kdiag.k, kdiag.silhouette, "o-", color=C["blue"], label="Silhouette")
a2 = a.twinx(); a2.plot(kdiag.k, kdiag.davies_bouldin, "s--", color=C["orange"], label="Davies-Bouldin"); a2.set_ylabel("Davies-Bouldin", fontsize=7)
a.axvline(K_MAIN, color="0.5", ls=":"); a.set_xlabel("Number of regimes k"); a.set_ylabel("Silhouette")
a.set_title("(b) Choice of k", fontsize=7)
h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); a.legend(h1 + h2, l1 + l2, frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
a = ax[0, 2]
im = a.imshow(P1, cmap="Blues", vmin=0, vmax=1)
for i in range(K_MAIN):
    for j in range(K_MAIN):
        a.text(j, i, f"{P1[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="w" if P1[i, j] > 0.6 else "k")
a.set_xticks(range(K_MAIN)); a.set_yticks(range(K_MAIN)); a.set_xticklabels([f"R{j}" for j in range(K_MAIN)]); a.set_yticklabels([f"R{j}" for j in range(K_MAIN)])
a.set_xlabel("To"); a.set_ylabel("From"); a.set_title("(c) 1-s transition probabilities", fontsize=7)
a = ax[1, 0]
xs = np.linspace(0, 40, 200)
G = np.array([np.mean(gen_main(n, rng)[0][:, None] <= xs[None, :], 0) for _ in range(100)])
a.fill_between(xs, np.percentile(G, 2.5, 0), np.percentile(G, 97.5, 0), color=C["green"], alpha=0.3, label="Generated (95%)")
a.plot(xs, np.mean(I[:, None] <= xs[None, :], 0), color="k", lw=1, label="Measured")
a.plot(xs, np.mean(I_syn[:, None] <= xs[None, :], 0), color=C["orange"], ls="--", lw=1, label="Physics synthetic")
a.set_xlabel("Battery current (A)"); a.set_ylabel("Cumulative fraction"); a.set_title("(d) Current distribution", fontsize=7); a.legend(frameon=False, fontsize=5.5)
a = ax[1, 1]
Lg = np.arange(0, 121)
AG = np.array([acf(gen_main(n, rng)[0], Lg) for _ in range(100)])
a.fill_between(Lg, np.percentile(AG, 2.5, 0), np.percentile(AG, 97.5, 0), color=C["green"], alpha=0.3, label="Generated (95%)")
a.plot(Lg, acf_meas[:121], color="k", lw=1, label="Measured")
a.plot(Lg, acf(I_syn, Lg), color=C["orange"], ls="--", lw=1, label="Physics synthetic")
a.axhline(0, color="0.7", lw=0.5); a.set_xlabel("Lag (s)"); a.set_ylabel("Autocorrelation"); a.set_title("(e) Autocorrelation", fontsize=7); a.legend(frameon=False, fontsize=5.5)
a = ax[1, 2]
for i in range(3):
    x = gen_main(600, rng)[0]; a.plot(np.arange(600) / 60, x + 40 * i, lw=0.4, color=[C["green"], C["blue"], C["red"]][i])
a.set_yticks([]); a.set_xlabel("Time (min)"); a.set_title("(f) Three generated profiles (offset 40 A)", fontsize=7)
fig.tight_layout(); savefig(fig, "fig_duty_ml")

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
for a, key, xl in ((ax[0], "life_svy_S", "Survey-anchored LFP life (y)"), (ax[1], "be_svy", "Break-even vs survey-anchored (months)"),
                   (ax[2], "be_svc3", "Break-even vs 3-year service life (months)")):
    data = [c_shape[key], c_energy_sz[key], c_both_sz[key], c_both[key]]
    data = [d[np.isfinite(d)] for d in data]
    a.boxplot(data, vert=False, widths=0.6, showfliers=False)
    a.set_yticks([1, 2, 3, 4]); a.set_yticklabels(["Shape only", "Energy, sized", "Shape + energy, sized", "Shape + energy, 5.12 kWh"] if a is ax[0] else ["", "", "", ""], fontsize=6)
    a.axvline(case_syn[key][0], color=C["orange"], ls="--", lw=1, label="Physics synthetic")
    a.axvline(c_central[key][0], color=C["green"], ls=":", lw=1, label="Central ML profile")
    a.set_xlabel(xl, fontsize=6.5)
ax[0].legend(frameon=False, fontsize=5.5, loc="lower left")
fig.tight_layout(); savefig(fig, "fig_duty_ml_life")
print(f"done in {time.time() - T0:.0f} s")
