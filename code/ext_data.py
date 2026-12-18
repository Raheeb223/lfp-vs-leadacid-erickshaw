"""Loaders for the external LFP calendar datasets (read-only; files under data/external are never modified).

K2: Stanford calendar study (Lam et al., Joule 2025; OSF doi:10.17605/OSF.IO/JU325).
228 Ah: Feng (2026), Mendeley Data doi:10.17632/dhr726bk6z.3.
TUM: Naumann et al. calendar set (the calibration data).
"""
import io, json, os, re, zipfile, collections
import numpy as np
import pandas as pd
import scipy.io as sio
from common import ROOT

MAX_PTS = 25            # points kept per cell (evenly spaced in time)
EXT = os.path.join(ROOT, "data", "external")
K2_ZIP = os.path.join(EXT, "stanford_osf_ju325_calendar", "joule_declass_sum.zip")
K2_IDS = os.path.join(EXT, "stanford_osf_ju325_calendar", "Joule_cell_id.csv")
A228_ZIP = os.path.join(EXT, "mendeley_dhr726bk6z_228Ah", "dataset_V2.zip")


# ----------------------------------------------------------------------------------------------- data
def load_k2():
    ids = pd.read_csv(K2_IDS)
    ids = ids[ids.Cell_chemistry.str.contains("LFP", case=False)]
    z = zipfile.ZipFile(K2_ZIP); names = set(z.namelist()); rows = []
    for _, r in ids.iterrows():
        fn = f"joule_declass_sum/{r.Cell_id}_sum.json"
        if fn not in names:
            continue                                   # 27 '_v2' cells listed in the map have no file
        d = json.loads(z.read(fn))
        s = pd.read_json(io.StringIO(d["summary_data"])) if isinstance(d["summary_data"], str) else pd.DataFrame(d["summary_data"])
        s = s[["Calendar_DateTime(days)", "RPT0.2C_0_D_capacity"]].dropna()
        if len(s) < 3:
            continue
        t = s["Calendar_DateTime(days)"].to_numpy(float); q = s["RPT0.2C_0_D_capacity"].to_numpy(float)
        t = t - t[0]; loss = 1 - q / q[0]
        keep = np.unique(np.linspace(0, len(t) - 1, min(MAX_PTS, len(t))).round().astype(int))
        for i in keep:
            rows.append(dict(src="K2", type=r.Cell_type.replace("K2 Energy ", ""), cell=r.Cell_id, T=float(r.Temperature),
                             SOC=float(r.SOC) / 100, t_d=t[i], loss=loss[i]))
    return pd.DataFrame(rows)


def load_tum():
    """TUM calendar set (Naumann et al. 2018; the data the paper's calendar term was calibrated on)."""
    from tum_data import load_calendar
    w = load_calendar(); rows = []
    for tp, g in w.groupby("tp"):
        g = g.dropna(subset=["q_rel"]).sort_values("t_h")
        keep = np.unique(np.linspace(0, len(g) - 1, min(MAX_PTS, len(g))).round().astype(int))
        for _, r in g.iloc[keep].iterrows():
            rows.append(dict(src="TUM", type="TUM 26650", cell=tp, T=float(r.T_C), SOC=float(r.SOC),
                             t_d=float(r.t_h) / 24, loss=1 - float(r.q_rel)))
    return pd.DataFrame(rows)


def load_228():
    """Capacity at each nominal checkpoint = largest full-discharge capacity of the characterisation file
    (Calibration data up to 28D, merged Static-discharge-OCV file from 35D; sign convention differs, so |.|)."""
    meta = {"B1": (45, .30), "B2": (25, .50), "B3": (45, .50), "B4": (60, .50), "B5": (45, .80), "B6": (45, 1.00)}
    z = zipfile.ZipFile(A228_ZIP); cap = collections.defaultdict(dict)
    pat = re.compile(r"(B\d)[^/]*/(\d+)D/Static discharge OCV/(Calibration data/)?Data_Extract\.mat$")
    for n in z.namelist():
        m = pat.match(n)
        if not m:
            continue
        d = sio.loadmat(io.BytesIO(z.read(n)))
        v = [np.abs(np.ravel(d[k]).astype(float)).max() for k in ("Total_Discharge_Capacity", "Discharge_Capacity")
             if k in d and np.size(d[k]) < 50]
        c, day = m.group(1), int(m.group(2))
        if v and (day not in cap[c] or m.group(3)):
            cap[c][day] = max(v)
    rows = []
    for c, dd in cap.items():
        q0 = dd[0]
        for day, q in sorted(dd.items()):
            rows.append(dict(src="228Ah", type="228Ah prismatic", cell=c, T=float(meta[c][0]), SOC=meta[c][1],
                             t_d=float(day), loss=1 - q / q0))
    return pd.DataFrame(rows)
