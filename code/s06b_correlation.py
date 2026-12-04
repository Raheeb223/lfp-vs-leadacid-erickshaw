"""Step 6b: sensitivity of the Monte Carlo result to correlations between uncertain inputs.

The base Monte Carlo (s06) samples all inputs independently. Two correlations are physically plausible but have no
data to estimate them, so they are imposed here as bracketing scenarios (Gaussian copula, same marginals, same seed):
  price-quality  : cheaper LFP packs have worse cells   -> rank correlation < 0 between LFP price and fade multiplier
  lead-acid grade: longer-lived lead-acid costs more     -> rank correlation > 0 between lead-acid price and N100
Other candidate correlations are already represented mechanistically in the model and are NOT sampled:
  ambient temperature -> degradation (Arrhenius terms); daily energy -> pack size (packs scaled to demand);
  lead-acid DoD -> life (Miner rule); charging schedule -> calendar ageing (hourly SOC profile).
"""
import os
import numpy as np, pandas as pd
from scipy.stats import norm
from common import save_json, load_json, RES, SEED
from lifesim import sim_lfp, sim_la, BASE

boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
RANGES = load_json("uncertainty.json")["ranges"]
names = list(RANGES)
lo = np.array([v[0] for v in RANGES.values()]); hi = np.array([v[1] for v in RANGES.values()])
N = 4000
iP, iM, iLA, iN = names.index("price_lfp"), names.index("cell_mult"), names.index("price_la"), names.index("N100")


def sample(rho_pq=0.0, rho_la=0.0):
    rng = np.random.default_rng(SEED)
    Z = rng.standard_normal((N, len(names)))
    # impose correlations through the Cholesky factor of each 2x2 block (Pearson rho on normal scores)
    Z[:, iM] = rho_pq * Z[:, iP] + np.sqrt(1 - rho_pq ** 2) * Z[:, iM]
    Z[:, iN] = rho_la * Z[:, iLA] + np.sqrt(1 - rho_la ** 2) * Z[:, iN]
    U = norm.cdf(Z)
    idx = rng.integers(0, len(boot), N)
    return lo + (hi - lo) * U, idx


def run(X, idx):
    d = {k: X[:, i] for i, k in enumerate(names)}
    E_day = d["wh_km"] * d["km_day"] / 1000; scale = E_day / BASE["E_day"]
    common = dict(E_day=E_day, km_day=d["km_day"], dT_amb=d["dT_amb"], tariff=d["tariff"], r=d["r"])
    lfp = sim_lfp(5.12 * scale, 0.9, 1, p_cal=boot[idx, :5], p_cyc=boot[idx, 5:], f_cal=d["cell_mult"], f_cyc=d["cell_mult"],
                  price_lfp=d["price_lfp"], charger_lfp=d["charger_lfp"], **common)
    la = sim_la(4.8 * scale, price_la=d["price_la"], N100=d["N100"], k_la=d["k_la"], T2_la=d["T2_la"], eta_la=d["eta_la"],
                scrap_la=d["scrap_la"], **common)
    return lfp, la


cases = [("Independent (copula sampling)", 0.0, 0.0), ("Price-quality, rho = -0.5", -0.5, 0.0), ("Price-quality, rho = -0.8", -0.8, 0.0),
         ("Lead-acid grade, rho = +0.5", 0.0, 0.5), ("Both, rho = -0.8 and +0.5", -0.8, 0.5)]
rows = []
for name, rpq, rla in cases:
    X, idx = sample(rpq, rla)
    lfp, la = run(X, idx)
    rs = pd.Series(X[:, iP]).rank().corr(pd.Series(X[:, iM]).rank())
    rows.append(dict(case=name, rho_pq=rpq, rho_la=rla, spearman_price_mult=float(rs),
                     p_lfp_cheaper=float(np.mean(lfp["lcos"] < la["lcos"])),
                     lcos_lfp_median=float(np.median(lfp["lcos"])), lcos_lfp_p975=float(np.percentile(lfp["lcos"], 97.5)),
                     lcos_la_median=float(np.median(la["lcos"])), life_lfp_median=float(np.median(lfp["first_life"]))))
df = pd.DataFrame(rows)
pd.set_option("display.width", 220); print(df.round(3).to_string())
save_json(dict(N=N, cases=rows), "correlation_sensitivity.json")
