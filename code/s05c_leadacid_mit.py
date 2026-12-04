"""Step 5c: test of the lead-acid ageing model against public laboratory cycling data (no refitting).

Data: Kumar R., "Lifetime Battery Cycle Data For Extreme Operating Conditions", MIT DSpace (2019),
https://dspace.mit.edu/entities/product/d007ce76-05e7-4fb5-abc5-7172bb61c254, file extreme_cycle_data.zip
(md5 fd0c1644463214d63628c9bded7ba23a), extracted to data/raw/mit_sla_kumar2019/x/. Collected for the MIT thesis
"A Cost-Effective Battery Management and Monitoring Strategy for Micro-Grids in India". 10 Ah 12 V sealed lead-acid
batteries, 1 s logging, full cycles at 25 and 45 degC under six protocols (from DATA_README.txt):
  control              charge 14.5 V / 3 A to 0.3 A,  discharge 5.8 A  to 10.5 V
  fast_discharge       as control, discharge 11.6 A
  slow_discharge       as control, discharge 4.3 A
  higher_charge_voltage   charge 16.5 V / 3 A to 1 A
  higher_charge_current   charge 14.5 V / 6 A to 0.5 A
  low_disconnect_voltage  discharge to 9 V
No licence is stated on the record; the data are used for analysis only and are not redistributed.

What is tested. The paper's lead-acid model (lifesim.sim_la) is an Ah-throughput model:
  loss = 0.2 * sum(AF / N),  N = N100 * DoD^-1,  AF = 2^((T-25)/10) for T > 25 degC,  end of life at 80 %.
With k = 1 the model's N100 is the lifetime throughput, in rated-capacity cycles, to its EOL criterion (80 %). Each
battery therefore gives an "equivalent N100" = Ah discharged until the capacity (5-cycle rolling median) first falls
to 80 % of its peak, divided by the rated 10 Ah. Batteries that never reached 80 % give a lower bound. The ratio of
these throughputs at 25 and 45 degC gives the measured temperature acceleration, compared with AF(45) = 4 (T2 = 10 K).
A linear fit of capacity versus throughput is also reported, but not used, because 45 degC curves drop fast and then
level off, so a straight line misrepresents them. The measured energy efficiency (Wh out / Wh in) is compared with
eta_la = 0.78.
"""
import os, re, sys, glob
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from common import RAW, PROC, RES, save_json, savefig, plt, C, MK

sys.stdout.reconfigure(encoding="utf-8")
DIR = os.path.join(RAW, "mit_sla_kumar2019", "x")
CACHE = os.path.join(PROC, "mit_sla_cycles.csv")
Q_RATED = 10.0
PROT = {"control": (5.8, 10.5), "fast_discharge": (11.6, 10.5), "slow_discharge": (4.3, 10.5),
        "higher_charge_voltage": (5.8, 10.5), "higher_charge_current": (5.8, 10.5), "low_disconnect_voltage": (5.8, 9.0)}


def parse_name(f):
    m = re.match(r"bat_num(\d+)_(\d+)c_(\d+)_cycle_(.+?)(?:_(\d))?\.csv$", os.path.basename(f))
    return dict(bat=int(m[1]), T=int(m[2]), scenario=m[4], rep=int(m[5] or 1))


def read_file(f):
    """Per-segment table for one CSV: one row per charge or discharge segment."""
    with open(f, errors="replace") as fh:
        head = [next(fh) for _ in range(12)]
    st_line = [l for l in head if l.startswith("Start Time")][0]
    start = pd.to_datetime(st_line.split(",", 1)[1].strip(), format="%m/%d/%Y %I:%M:%S %p")
    hrow = [i for i, l in enumerate(head) if l.startswith("Action")][0]
    out = []
    for ch in pd.read_csv(f, skiprows=hrow, chunksize=1_000_000, usecols=[0, 1, 2, 3, 4, 5], low_memory=False):
        ch.columns = ["a", "V", "I", "P", "Ah", "Wh"]
        ch = ch[ch.a.isin(["Charge", "Discharge(CC)"])]
        for c in ["V", "I", "P", "Ah", "Wh"]:
            ch[c] = pd.to_numeric(ch[c], errors="coerce")
        out.append(ch)
    d = pd.concat(out, ignore_index=True)
    d["seg"] = (d.a != d.a.shift()).cumsum()
    d["k"] = np.arange(len(d))
    g = d.groupby("seg").agg(a=("a", "first"), n=("a", "size"), k0=("k", "first"), Ah=("Ah", "max"), Wh=("Wh", "max"),
                             Isum=("I", "sum"), Psum=("P", "sum"), Imean=("I", "mean"), Vmin=("V", "min"), Vmax=("V", "max"))
    g["Ah_int"] = g.Isum / 3600; g["Wh_int"] = g.Psum / 3600          # 1 s sampling
    g["t_h"] = g.k0 / 3600.0
    g["start"] = start
    return g.drop(columns=["Isum", "Psum"]).reset_index(drop=True)


def process(f):
    meta = parse_name(f)
    g = read_file(f)
    g["file"] = os.path.basename(f)
    for k, v in meta.items():
        g[k] = v
    return g


def build_cache():
    files = sorted(glob.glob(os.path.join(DIR, "bat_num*.csv")))
    with ProcessPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2) - 1))) as ex:
        parts = list(ex.map(process, files))
    seg = pd.concat(parts, ignore_index=True)
    seg.to_csv(CACHE, index=False)
    return seg


if __name__ == "__main__":
    if not os.path.exists(CACHE):
        print("Reading MIT lead-acid CSV files (2.4 GB, one pass) ...")
        build_cache()
    seg = pd.read_csv(CACHE, parse_dates=["start"])

    # ---------------------------------------------------------------- one row per full cycle
    cyc = []
    for (bat, T, scen), gb in seg.groupby(["bat", "T", "scenario"]):
        I_dis, V_cut = PROT[scen]
        gb = gb.sort_values(["start", "k0"])                         # files of one battery in chronological order
        gb["t_abs"] = (gb.start - gb.start.min()).dt.total_seconds() / 3600 + gb.t_h
        rows = gb.to_dict("records")
        last_ch = None
        for r in rows:
            if r["a"] == "Charge":
                last_ch = r
                continue
            ok = (r["n"] > 600) and (r["Vmin"] <= V_cut + 0.05) and (abs(r["Imean"] - I_dis) < 0.5)
            if not ok:
                continue
            cyc.append(dict(bat=bat, T=T, scenario=scen, t_h=r["t_abs"], Ah=r["Ah"], Wh=r["Wh"],
                            Ah_ch=last_ch["Ah_int"] if last_ch else np.nan, Wh_ch=last_ch["Wh_int"] if last_ch else np.nan))
            last_ch = None
    cyc = pd.DataFrame(cyc)
    cyc["n"] = cyc.groupby("bat").cumcount() + 1
    cyc["cumAh"] = cyc.groupby("bat").Ah.cumsum()

    # ---------------------------------------------------------------- per-battery metrics
    rows = []
    for bat, g in cyc.groupby("bat"):
        g = g.reset_index(drop=True)
        T, scen = g["T"].iloc[0], g.scenario.iloc[0]
        sm = g.Ah.rolling(5, center=True, min_periods=1).median()
        i_pk = int(sm.idxmax()); Q_pk = float(sm.iloc[i_pk])
        post = g.iloc[i_pk:]
        rel = post.Ah / Q_pk
        x = post.cumAh - post.cumAh.iloc[0]
        slope, icpt = np.polyfit(x, rel, 1)                          # fractional loss per Ah (negative)
        r2 = 1 - np.sum((rel - (slope * x + icpt)) ** 2) / np.sum((rel - rel.mean()) ** 2)
        relsm = (g.Ah.rolling(5, center=True, min_periods=1).median() / Q_pk).iloc[i_pk:]
        hit = relsm[relsm <= 0.8]
        n80 = int(g.n.iloc[hit.index[0]]) if len(hit) else None
        thr80 = float(g.cumAh.iloc[hit.index[0]] / Q_RATED) if len(hit) else None
        ahs = post.Ah.iloc[:10].median()
        eff = (g.Wh / g.Wh_ch).iloc[1:]
        rows.append(dict(bat=bat, T=T, scenario=scen, n_cycles=int(len(g)), days=float(g.t_h.iloc[-1] / 24),
                         Q_first=float(g.Ah.iloc[0]), Q_peak=Q_pk, n_peak=int(g.n.iloc[i_pk]), DoD_rated=float(ahs / Q_RATED),
                         loss_end=float(1 - relsm.iloc[-1]), n80=n80, reached80=n80 is not None,
                         # with k = 1 the model's N100 equals the rated-capacity throughput to 80 % (its EOL criterion)
                         N100_eq=thr80, N100_eq_lowerbound=float(g.cumAh.iloc[-1] / Q_RATED) if thr80 is None else None,
                         slope_per_Ah=float(-slope), r2_linear=float(r2),
                         N100_eq_slope=float(0.2 / (-slope * Q_RATED)) if slope < 0 else np.inf,
                         throughput_to_end=float(g.cumAh.iloc[-1] / Q_RATED),
                         eta_Wh=float(eff.median()), eta_Ah=float((g.Ah / g.Ah_ch).iloc[1:].median())))
    res = pd.DataFrame(rows).sort_values(["scenario", "T", "bat"])
    pd.set_option("display.width", 250)
    print(res.round(4).to_string(index=False))

    # temperature acceleration: ratio of throughput to 80 % at 25 and 45 degC, per protocol (25 degC replicates averaged;
    # protocols whose 25 degC batteries did not reach 80 % are skipped). Implied doubling interval T2 = 20 K / log2(AF).
    af = []
    for scen, g in res.groupby("scenario"):
        s25 = g[(g["T"] == 25) & g.reached80].N100_eq; s45 = g[(g["T"] == 45) & g.reached80].N100_eq
        if len(s25) and len(s45):
            a = float(s25.mean() / s45.mean())
            af.append(dict(scenario=scen, thr80_25=float(s25.mean()), thr80_45=float(s45.mean()), AF_meas=a,
                           T2_implied=float(20 / np.log2(a)) if a > 1 else np.inf, n25=int(len(s25))))
    af = pd.DataFrame(af)
    print(af.round(3).to_string(index=False))
    ctrl25 = res[(res.scenario == "control") & (res["T"] == 25)]
    std25 = res[(res["T"] == 25) & res.scenario.isin(["control", "fast_discharge", "slow_discharge"])]
    summary = dict(
        source="Kumar R., MIT DSpace (2019), Lifetime Battery Cycle Data For Extreme Operating Conditions",
        batteries=res.replace({np.inf: None}).to_dict("records"), temperature_acceleration=af.to_dict("records"),
        AF_model_45=4.0, AF_meas_median=float(af.AF_meas.median()), AF_meas_min=float(af.AF_meas.min()), AF_meas_max=float(af.AF_meas.max()),
        T2_implied_median=float(af.T2_implied.median()), T2_implied_range=[float(af.T2_implied.min()), float(af.T2_implied.max())],
        n80_25=res[(res["T"] == 25) & res.reached80].n80.astype(int).tolist(), n80_45=res[(res["T"] == 45)].n80.astype(int).tolist(),
        N100_eq_control25=ctrl25.N100_eq.tolist(), N100_eq_control25_mean=float(ctrl25.N100_eq.mean()),
        N100_eq_std25_range=[float(std25.N100_eq.min()), float(std25.N100_eq.max())],
        N100_eq_all25_range=[float(res[(res["T"] == 25) & res.reached80].N100_eq.min()), float(res[(res["T"] == 25) & res.reached80].N100_eq.max())],
        N100_eq_45_range=[float(res[res["T"] == 45].N100_eq.min()), float(res[res["T"] == 45].N100_eq.max())],
        n_reached80=int(res.reached80.sum()), n_batteries=int(len(res)),
        r2_linear_median=float(res.r2_linear.median()),
        eta_Wh_median=float(res.eta_Wh.median()), eta_Wh_range=[float(res.eta_Wh.min()), float(res.eta_Wh.max())],
        eta_Wh_control25=ctrl25.eta_Wh.tolist(), eta_model=0.78)
    save_json(summary, "mit_sla_validation.json")
    cyc.to_csv(os.path.join(PROC, "mit_sla_percycle.csv"), index=False)
    print({k: v for k, v in summary.items() if k not in ("batteries", "temperature_acceleration")})

    # ---------------------------------------------------------------- figure
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw=dict(width_ratios=[1.35, 1]))
    a = ax[0]
    sc_col = {"control": C["blue"], "fast_discharge": C["red"], "slow_discharge": C["green"]}
    for i, (bat, g) in enumerate(cyc[cyc.scenario.isin(sc_col)].groupby("bat")):
        r = res[res.bat == bat].iloc[0]
        a.plot(g.cumAh / Q_RATED, g.Ah.rolling(5, center=True, min_periods=1).median() / r.Q_peak, color=sc_col[r.scenario],
               lw=0.9, ls="-" if r["T"] == 25 else "--")
    for N100, ls in ((210, ":"), (400, "-"), (1020, ":")):
        xx = np.array([0, 400])
        a.plot(xx, 1 - 0.2 * xx / N100, color=C["grey"], lw=0.7, ls=ls)
        a.text(xx[-1] + 6, 1 - 0.2 * xx[-1] / N100 + 0.02, f"N100 = {N100}", fontsize=6, color=C["grey"], va="center", ha="left")
    a.axhline(0.8, color="k", lw=0.5)
    a.set_xlim(0, 500); a.set_ylim(0.3, 1.05)
    a.set_xlabel("Ah discharged / rated capacity (equivalent full cycles)"); a.set_ylabel("Capacity / peak capacity")
    a.set_title("(a) 10 Ah SLA, full cycles: measured vs model lines")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, lw=1.2) for c in sc_col.values()] + [Line2D([], [], color="k", lw=0.9, ls=s) for s in ("-", "--")] + [Line2D([], [], color=C["grey"], lw=0.8)]
    a.legend(h, ["control (5.8 A)", "fast discharge (11.6 A)", "slow discharge (4.3 A)", "25 °C", "45 °C", "model, linear to 80 %"], frameon=False, fontsize=6.2, loc="lower right")
    b = ax[1]
    order = ["control", "fast_discharge", "slow_discharge", "higher_charge_voltage", "higher_charge_current", "low_disconnect_voltage"]
    lab = ["control", "fast dis.", "slow dis.", "high V ch.", "high I ch.", "low cut-off"]
    for j, sc in enumerate(order):
        for T, mk, off in ((25, "o", -0.12), (45, "^", 0.12)):
            g = res[(res.scenario == sc) & (res["T"] == T)]
            col = C["blue"] if T == 25 else C["red"]
            v = g[g.reached80].N100_eq
            b.plot(np.full(len(v), j + off), v, mk, ms=4.5, color=col, mfc="white" if T == 45 else None)
            u = g[~g.reached80].N100_eq_lowerbound            # did not reach 80 %: lower bound
            b.plot(np.full(len(u), j + off), u, mk, ms=4.5, color=col, mfc="none", alpha=0.6)
            for y in u:
                b.annotate("", xy=(j + off, y * 1.35), xytext=(j + off, y), arrowprops=dict(arrowstyle="->", color=col, lw=0.6))
    b.axhspan(210, 1020, color=C["grey"], alpha=0.12, lw=0); b.axhline(400, color=C["grey"], lw=0.8)
    b.text(5.45, 420, "paper: base 400, range 210-1020", fontsize=6, color=C["grey"], va="bottom", ha="right")
    b.set_yscale("log"); b.set_xticks(range(len(order))); b.set_xticklabels(lab, rotation=35, ha="right", fontsize=7)
    b.set_ylim(10, 1500)
    b.set_ylabel("Throughput to 80 % (rated cycles)"); b.set_title("(b) Equivalent N100 per battery")
    b.legend([Line2D([], [], marker="o", ls="none", color=C["blue"]), Line2D([], [], marker="^", ls="none", color=C["red"], mfc="white")],
             ["25 °C", "45 °C"], frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout(w_pad=1.0); savefig(fig, "fig_la_mit_validation")
