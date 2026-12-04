"""Loaders for the TUM (Naumann et al.) LFP/graphite calendar and cycle ageing datasets."""
import os, re, glob
import numpy as np, pandas as pd, scipy.io as sio
from common import RAW

CAL_DIR = os.path.join(RAW, "tum_kxh42bfgtj")
CYC_DIR = os.path.join(RAW, "tum_6hgyr25h8d")
Q_NOM = 3.0  # Ah, Sony/Murata US26650FTC1


def load_calendar():
    """Return long DataFrame: tp, T_C, SOC, t_h, Q_Ah, q_rel, R_mOhm."""
    out = []
    for fname, col in (("DischargeCapacity.xlsx", "Q_Ah"), ("ResistanceR_DC10s.xlsx", "R_mOhm")):
        x = pd.read_excel(os.path.join(CAL_DIR, fname), header=None)
        names = x.iloc[1, 1:].tolist()
        t = pd.to_numeric(x.iloc[2:, 0], errors="coerce").values
        for j, nm in enumerate(names, start=1):
            v = pd.to_numeric(x.iloc[2:, j], errors="coerce").values
            m = re.match(r"TP_(-?[\d.]+)\D*C,([\d.]+)%SOC", str(nm))
            for ti, vi in zip(t, v):
                if np.isfinite(ti) and np.isfinite(vi):
                    out.append(dict(tp=str(nm), T_C=float(m.group(1)), SOC=float(m.group(2)) / 100, t_h=ti, var=col, val=vi))
    df = pd.DataFrame(out)
    w = df.pivot_table(index=["tp", "T_C", "SOC", "t_h"], columns="var", values="val").reset_index()
    w = w.sort_values(["tp", "t_h"])
    w["q_rel"] = w.groupby("tp")["Q_Ah"].transform(lambda s: s / s.iloc[0])
    w["r_rel"] = w.groupby("tp")["R_mOhm"].transform(lambda s: s / s.iloc[0])
    return w


def _parse_legend(s):
    s = str(s)
    T = float(re.search(r"_(\d+)\D*C_", s).group(1))
    soc = float(re.search(r"_([\d.]+)%SOC", s).group(1)) / 100
    dod = re.search(r"_([\d.]+)%DOD", s)
    cr = re.search(r"DOD_([\d.]+)C_([\d.]+)C", s)
    cv = s.endswith("CC+CV")
    return dict(T_C=T, SOC=soc, DoD=float(dod.group(1)) / 100 if dod else np.nan,
                C_ch=float(cr.group(1)) if cr else np.nan, C_dis=float(cr.group(2)) if cr else np.nan, CV=cv)


def load_cycle():
    """Return long DataFrame of all static cycle test points (deduplicated)."""
    rows = []
    for f in sorted(glob.glob(os.path.join(CYC_DIR, "x*_Capacity_CC_CV_FEC.mat"))):
        m = sio.loadmat(f, squeeze_me=True)
        X, Y, Ymin, Ymax, L = m["X_Axis_Data_Mat"], m["Y_Axis_Data_Mat"], m["Y_Axis_Data_Min_Mat"], m["Y_Axis_Data_Max_Mat"], m["Legend_Vec"]
        for j, lg in enumerate(np.atleast_1d(L)):
            p = _parse_legend(lg)
            key = f"{p['T_C']:.0f}C_{p['SOC']*100:.0f}SOC_{p['DoD']*100:.0f}DOD_{p['C_ch']:g}C{p['C_dis']:g}C" + ("_CV" if p["CV"] else "")
            for i in range(X.shape[0]):
                if np.isfinite(X[i, j]) and np.isfinite(Y[i, j]) and (i == 0 or X[i, j] > 0):
                    rows.append(dict(key=key, FEC=X[i, j], q_rel=Y[i, j], q_min=Ymin[i, j], q_max=Ymax[i, j], **p))
    df = pd.DataFrame(rows).drop_duplicates(subset=["key", "FEC"]).sort_values(["key", "FEC"])
    # elapsed time estimate (h): each FEC = one full charge + one full discharge equivalent
    df["t_h"] = df["FEC"] * (1 / df["C_ch"] + 1 / df["C_dis"])
    return df.reset_index(drop=True)


def load_profiles():
    """Dynamic load-collective (PV home storage) tests: FEC and time axes."""
    a = sio.loadmat(os.path.join(CYC_DIR, "Loadcollectives_Capacity_CC_CV_FEC.mat"), squeeze_me=True)
    b = sio.loadmat(os.path.join(CYC_DIR, "Loadcollectives_Capacity_CC_CV_Time.mat"), squeeze_me=True)
    out = []
    for j, lg in enumerate(a["Legend_Vec"]):
        name = "PV" if "PVPRL" not in lg else "PV+PRL"
        soc = float(re.search(r"_([\d.]+)%SOC", lg).group(1)) / 100
        for i in range(a["X_Axis_Data_Mat"].shape[0]):
            fec, ts, q = a["X_Axis_Data_Mat"][i, j], b["X_Axis_Data_Mat"][i, j], a["Y_Axis_Data_Mat"][i, j]
            if np.isfinite(fec) and np.isfinite(q) and (i == 0 or fec > 0):
                out.append(dict(profile=name, SOC=soc, T_C=40.0, FEC=fec, t_h=ts / 3600, q_rel=q,
                                q_min=a["Y_Axis_Data_Min_Mat"][i, j], q_max=a["Y_Axis_Data_Max_Mat"][i, j]))
    return pd.DataFrame(out)


if __name__ == "__main__":
    cal = load_calendar(); cyc = load_cycle(); pr = load_profiles()
    pd.set_option("display.width", 200)
    last = cal.groupby("tp").tail(1)[["tp", "T_C", "SOC", "t_h", "q_rel", "r_rel"]]
    print(last.to_string())
    print(cyc.groupby("key").agg(n=("FEC", "size"), FEC_max=("FEC", "max"), t_max=("t_h", "max"), q_end=("q_rel", "last")).to_string())
    print(pr.groupby("profile").agg(n=("FEC", "size"), FEC_max=("FEC", "max"), t_max=("t_h", "max"), q_end=("q_rel", "last")).to_string())
