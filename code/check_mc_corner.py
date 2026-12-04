"""Check which inputs characterise the Monte Carlo samples where LFP is more expensive than lead-acid."""
import os, numpy as np
from common import RES, SEED, load_json
import importlib.util, sys
spec = importlib.util.spec_from_file_location("unc", os.path.join(os.path.dirname(__file__), "s06_uncertainty.py"))
# re-create the same Monte Carlo draws as s06 (same seed and order) without re-running Sobol
from lifesim import sim_lfp, sim_la, BASE, E_LA_STD
rng = np.random.default_rng(SEED)
boot = np.load(os.path.join(RES, "fade_bootstrap.npy"))
RANGES = load_json("uncertainty.json")["ranges"]
names = list(RANGES)
lo = np.array([v[0] for v in RANGES.values()]); hi = np.array([v[1] for v in RANGES.values()])
N = 4000
X = lo + (hi - lo) * rng.random((N, len(RANGES)))
idx = rng.integers(0, len(boot), N)
d = {k: X[:, i] for i, k in enumerate(names)}
E_day = d["wh_km"] * d["km_day"] / 1000; scale = E_day / BASE["E_day"]
common = dict(E_day=E_day, km_day=d["km_day"], dT_amb=d["dT_amb"], tariff=d["tariff"], r=d["r"])
lfp = sim_lfp(5.12 * scale, 0.9, 1, p_cal=boot[idx, :5], p_cyc=boot[idx, 5:], f_cal=d["cell_mult"], f_cyc=d["cell_mult"],
              price_lfp=d["price_lfp"], charger_lfp=d["charger_lfp"], **common)
la = sim_la(E_LA_STD * scale, price_la=d["price_la"], N100=d["N100"], k_la=d["k_la"], T2_la=d["T2_la"], eta_la=d["eta_la"], scrap_la=d["scrap_la"], **common)
worse = lfp["lcos"] > la["lcos"]
print("P(LFP cheaper)", 1 - worse.mean())
for k in ("N100", "cell_mult", "price_lfp", "price_la", "T2_la"):
    print(f"{k:10s} all median {np.median(d[k]):9.2f} | LFP-worse median {np.median(d[k][worse]):9.2f}  p10-p90 {np.percentile(d[k][worse],10):.2f}-{np.percentile(d[k][worse],90):.2f}")
print("share of LFP-worse samples with N100>700 and cell_mult>1.75:", np.mean((d['N100'][worse] > 700) & (d['cell_mult'][worse] > 1.75)))
print("share of LFP-worse samples with N100>600:", np.mean(d['N100'][worse] > 600))
