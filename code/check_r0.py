"""Sanity check: ohmic resistance from instantaneous voltage steps at current changes (CALCE A123, 25 degC)."""
import glob, os
import numpy as np, pandas as pd
from common import RAW, save_json

f = glob.glob(os.path.join(RAW, "calce", "A123_DST-US06-FUDS-25", "*", "A1-007-*.xlsx"))[0]
d = pd.read_excel(f, sheet_name=None)
d = d[[k for k in d if k.startswith("Channel")][0]]
dt = np.diff(d["Test_Time(s)"].values); dI = np.diff(d["Current(A)"].values); dV = np.diff(d["Voltage(V)"].values)
m = (np.abs(dI) > 0.5) & (dt < 1.5)
r = dV[m] / dI[m]
out = dict(n_steps=int(m.sum()), R_step_median_ohm=float(np.median(r)), R_step_iqr=np.percentile(r, [25, 75]).tolist(), dt_median_s=float(np.median(dt)))
print(out)
save_json(out, "r0_check.json")
