"""Step 4c: figures for the circuit model and its Simulink implementation (built and run by matlab/s04b_simulink_pack.m).

fig05c_thevenin_circuit       CONCEPTUAL: 1RC Thevenin circuit with pack-level parameter values, inputs and outputs.
fig06d_simulink_architecture  CONCEPTUAL drawing of the actual Simulink block structure (same subsystem names and signals).
fig06e_simulink_subsystems    ACTUAL Simulink diagrams exported by the build script (four subsystems).
fig06b_simulink               ACTUAL outputs: Python vs Simulink, 1 s resolution, 5 kWh pack, one operating day.
Writes results/simulink_trace_compare.json (error statistics).
"""
import os
import numpy as np, pandas as pd
import matplotlib.patches as mp
from common import load_json, save_json, savefig, plt, C, PROC, FIG
from packsim import simulate_day, NS, R0Q, R1Q, TAU

sl = load_json("simulink_pack.json")
cyc = pd.read_csv(os.path.join(PROC, "rickshaw_cycle_1h.csv"))
P = np.tile(cyc.P_batt_W.values, 8)

# ------------------------------------------------------------------ Python vs Simulink traces (1 s)
cmp = {}
traces = {}
for E, soh in ((5.0, 1.0), (5.12, 1.0), (5.12, 0.8)):
    tag = f"{E:g}kWh_soh{soh:g}".replace(".", "p")
    sim = pd.read_csv(os.path.join(PROC, f"simulink_trace_{tag}.csv"))
    py = simulate_day(P, E, T_amb=28.0, soh=soh, trace=True)["trace"]
    n = min(len(sim), len(py))
    s, p = sim.iloc[:n].reset_index(drop=True), py.iloc[:n].reset_index(drop=True)
    drive = s.t_s < 8 * 3600
    dv = (s.v_pack - p.v_pack).values; dsoc = (s.soc - p.soc).values; dT = (s.T_C - p.T_C).values
    cmp[tag] = dict(E=E, soh=soh, n=n,
                    v_rmse_drive_mV=1000 * float(np.sqrt(np.mean(dv[drive] ** 2))),
                    v_maxabs_drive_mV=1000 * float(np.abs(dv[drive]).max()),
                    v_rmse_all_mV=1000 * float(np.sqrt(np.mean(dv ** 2))),
                    v_maxabs_all_mV=1000 * float(np.abs(dv).max()),
                    soc_maxabs_pp=100 * float(np.abs(dsoc).max()),
                    T_maxabs_K=float(np.abs(dT).max()),
                    v_mean=float(s.v_pack.mean()))
    traces[tag] = (s, p)
save_json(cmp, "simulink_trace_compare.json")
for k, v in cmp.items():
    print(k, {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()})

# ------------------------------------------------------------------ fig06b: actual comparison
s, p = traces["5kWh_soh1"]
h = s.t_s / 3600
fig, ax = plt.subplots(2, 2, figsize=(7.4, 5.0))
a = ax[0, 0]
a.plot(h, s.v_pack, color=C["blue"], lw=0.35, label="Simulink")
a.plot(h, p.v_pack, color=C["orange"], lw=0.35, ls="--", label="Python")
a.axvline(8, color=C["grey"], lw=0.6, ls=":")
a.set_ylim(48, 58); a.set_xlabel("Time from start of shift (h)"); a.set_ylabel("Pack terminal voltage (V)")
a.text(4, 57.3, "drive", ha="center", fontsize=7); a.text(9.9, 57.3, "charge", ha="center", fontsize=7)
a.legend(frameon=False, loc="lower left", fontsize=6.5); a.set_title("(a) Terminal voltage, 5 kWh pack")
a = ax[0, 1]
z = (h >= 2) & (h < 2 + 600 / 3600)
a.plot(3600 * (h[z] - 2), s.v_pack[z], color=C["blue"], lw=0.9, label="Simulink")
a.plot(3600 * (h[z] - 2), p.v_pack[z], color=C["orange"], lw=0.9, ls="--", label="Python")
a2 = a.twinx(); a2.plot(3600 * (h[z] - 2), s.I_A[z], color=C["grey"], lw=0.5, alpha=0.7); a2.grid(False)
a2.set_ylabel("Current (A, + discharge)", color=C["grey"]); a2.spines["right"].set_visible(True)
a.set_zorder(a2.get_zorder() + 1); a.patch.set_visible(False)
a.set_xlabel("Time from 2 h into the shift (s)"); a.set_ylabel("Pack voltage (V)"); a.set_title("(b) 10-min excerpt")
a.legend(frameon=False, loc="lower left", fontsize=6.5)
a = ax[1, 0]
a.semilogy(h, np.maximum(1000 * np.abs(s.v_pack - p.v_pack), 1e-4), color=C["blue"], lw=0.35)
a.axvline(8, color=C["grey"], lw=0.6, ls=":")
a.set_ylim(1e-4, 2e3)
a.set_xlabel("Time from start of shift (h)"); a.set_ylabel("|Simulink − Python| voltage (mV)")
c5 = cmp["5kWh_soh1"]
a.text(4, 3e1, f"drive: RMSE {c5['v_rmse_drive_mV']:.3f} mV\nmax {c5['v_maxabs_drive_mV']:.2f} mV", ha="center", fontsize=6.5)
a.text(9.9, 3e2 * 0 + 2.5e-3, "charge: power\ndefinitions differ\n(see text)", ha="center", fontsize=6.5)
a.set_title("(c) Voltage difference (log scale)")
a = ax[1, 1]
a.plot(h, 100 * s.soc, color=C["green"], lw=0.9, label="SOC, Simulink")
a.plot(h, 100 * p.soc, color=C["black"], lw=0.7, ls=":", label="SOC, Python")
a.set_xlabel("Time from start of shift (h)"); a.set_ylabel("SOC (%)")
a3 = a.twinx(); a3.plot(h, s.T_C, color=C["red"], lw=0.8, ls="--", label="Temperature, Simulink")
a3.plot(h, p.T_C, color=C["purple"], lw=0.7, ls=":", label="Temperature, Python")
a3.set_ylabel("Pack temperature (°C)"); a3.spines["right"].set_visible(True); a3.grid(False)
h1, l1 = a.get_legend_handles_labels(); h2, l2 = a3.get_legend_handles_labels()
a.legend(h1 + h2, l1 + l2, frameon=False, loc="upper center", fontsize=5.8, ncol=2, bbox_to_anchor=(0.5, 1.0))
a.set_ylim(20, 125); a3.set_ylim(27.5, 33.5)
a.set_title(f"(d) SOC (max diff {c5['soc_maxabs_pp']:.3f} pp) and temperature")
fig.tight_layout(); savefig(fig, "fig06b_simulink")

# ------------------------------------------------------------------ fig05c: conceptual Thevenin circuit
E = 5.0; Q = E * 1000 / (NS * 3.2); R0 = NS * R0Q / Q; R1 = NS * R1Q / Q; C1 = TAU / R1
fig, ax = plt.subplots(figsize=(7.2, 3.0)); ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")
k = dict(color="k", lw=1.1)


def res(x0, x1, y):  # zig-zag resistor between x0 and x1 at height y
    xs = np.linspace(x0, x1, 13); ys = y + np.r_[0, np.tile([1.2, -1.2], 5), 1.2, 0][:13] * np.r_[0, np.ones(11), 0]
    ax.plot(xs, ys, **k)


# OCV source
ax.add_patch(mp.Circle((12, 21), 4.2, fill=False, **k)); ax.text(12, 22.6, "+", ha="center", fontsize=9); ax.text(12, 18.2, "−", ha="center", fontsize=10)
ax.text(17.2, 21, "OCV(SOC)", ha="left", va="center", fontsize=8)
ax.plot([12, 12], [25.2, 34], **k); ax.plot([12, 12], [16.8, 8], **k)
ax.plot([12, 22], [34, 34], **k); res(22, 32, 34); ax.text(27, 37.2, f"$R_0$ = {1000 * R0:.1f} mΩ", ha="center", fontsize=8)
ax.plot([32, 40], [34, 34], **k)
# RC branch
ax.plot([40, 40], [28, 40], **k); ax.plot([58, 58], [28, 40], **k)
ax.plot([40, 44], [40, 40], **k); res(44, 54, 40); ax.plot([54, 58], [40, 40], **k)
ax.text(49, 42.6, f"$R_1$ = {1000 * R1:.1f} mΩ", ha="center", fontsize=8)
ax.plot([40, 48], [28, 28], **k); ax.plot([48, 48], [25.5, 30.5], **k); ax.plot([50, 50], [25.5, 30.5], **k); ax.plot([50, 58], [28, 28], **k)
ax.text(49, 15.5, f"$C_1 = \\tau_1/R_1$ = {C1 / 1000:.1f} kF\n($\\tau_1$ = {TAU:.0f} s)", ha="center", fontsize=7.5)
ax.annotate("", xy=(58, 22), xytext=(40, 22), arrowprops=dict(arrowstyle="<->", lw=0.6))
ax.text(49, 22.8, "$v_1$", ha="center", fontsize=8)
ax.plot([58, 66], [34, 34], **k); ax.plot([12, 66], [8, 8], **k)
ax.add_patch(mp.Circle((66, 34), 0.8, fill=True, color="k")); ax.add_patch(mp.Circle((66, 8), 0.8, fill=True, color="k"))
ax.annotate("", xy=(66, 11), xytext=(66, 31), arrowprops=dict(arrowstyle="<->", lw=0.8))
ax.text(67.3, 21, "$v_t$", fontsize=9, va="center")
ax.annotate("", xy=(20, 34), xytext=(15, 34), arrowprops=dict(arrowstyle="-|>", lw=0.9))
ax.text(14, 30.8, "$I$ (> 0 discharge)", fontsize=7, ha="left")
# equations and I/O
ax.text(80, 40, "Equations (pack, 16S)", fontsize=8, weight="bold")
ax.text(80, 36.5, "$v_t = \\mathrm{OCV}(\\mathrm{SOC}) - v_1 - R_0 I$", fontsize=7.5)
ax.text(80, 33.0, "$\\mathrm{d}v_1/\\mathrm{d}t = (R_1 I - v_1)/\\tau_1$", fontsize=7.5)
ax.text(80, 29.5, "$\\mathrm{d\\,SOC}/\\mathrm{d}t = -I/(3600\\,Q\\,\\mathrm{SOH})$", fontsize=7.5)
ax.text(80, 26.0, "$P = v_t I$  (solved for $I$)", fontsize=7.5)
ax.text(80, 22.5, "$m c_p\\,\\mathrm{d}T/\\mathrm{d}t = I^2R_0 + v_1 I - hA(T-T_a)$", fontsize=7.5)
ax.text(80, 16.5, "Inputs: $P(t)$, $T_a$, SOH", fontsize=7.5, color=C["blue"])
ax.text(80, 13.0, "Outputs: $v_t$, $I$, SOC, $T$, losses, FEC", fontsize=7.5, color=C["red"])
ax.text(80, 7.0, f"Values for a 5 kWh pack\n($Q$ = {Q:.1f} Ah; cell values ×16/Q)", fontsize=6.8, color=C["grey"])
ax.text(0, 0.5, "Conceptual schematic; parameter values are those identified on CALCE A123 DST data (cell-level fit) and scaled to the pack.",
        fontsize=6.5, color=C["grey"])
savefig(fig, "fig05c_thevenin_circuit")

# ------------------------------------------------------------------ fig06d: conceptual architecture of the actual model
fig, ax = plt.subplots(figsize=(7.4, 4.8)); ax.set_xlim(0, 100); ax.set_ylim(-10, 60); ax.axis("off")
lab_bg = dict(facecolor="white", edgecolor="none", pad=0.4)  # labels sit on a white patch so wires never run through them


def blk(x, y, w, h, title, eq, dashed=False):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8", fc="white", ec="k",
                                   lw=0.8, ls=(0, (3, 2)) if dashed else "-"))
    ax.text(x + w / 2, y + h - 1.2, title, ha="center", va="top", fontsize=7, weight="bold")
    ax.text(x + w / 2, y + (h - 3.6) / 2, eq, ha="center", va="center", fontsize=6.2, linespacing=1.35)


def arr(x0, y0, x1, y1, lab="", dx=0, dy=0.9):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="k", shrinkA=0, shrinkB=0))
    if lab:
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, lab, ha="center", va="center", fontsize=6, color="k", bbox=lab_bg)


# solid boxes = Simulink subsystems; dashed boxes = external inputs and the link to the ageing loop
blk(1, 44, 16, 12, "Load_Input", "drive cycle $P(t)$, 1 s\n$t \\geq 8$ h: $P=-P_{ch}$\n(0.2C const. power)")
blk(1, 24, 16, 9, "SOH input", "from ageing loop\n(1.0 new, 0.8 EOL)", dashed=True)
blk(1, 6, 16, 9, "Ambient $T_a$", "28 °C (Dhaka\nhot-season mean)", dashed=True)
blk(25, 43, 20, 14, "Current_Solver", "MATLAB Function:\n$I=\\dfrac{a-\\sqrt{a^2-4R_0P}}{2R_0}$\n$a = V_{oc}-v_1$")
blk(26, 26, 18, 11, "OCV", "1-D lookup (A123\nC/20 mean) × 16")
blk(25, 8, 20, 11, "SOC_Counter", "$\\dot{SOC}=-I/(3600\\,Q\\,SOH)$\nintegrator, SOC$_0$ = 1")
blk(52, 46, 18, 10, "Thevenin_RC", "$\\dot v_1=(R_1I-v_1)/\\tau_1$")
blk(52, 32, 18, 10, "Terminal_Voltage", "$v_t=V_{oc}-v_1-R_0I$")
blk(52, 17, 18, 11, "Thermal", "$mc_p\\dot T=I^2R_0+v_1I$\n$-\\,hA(T-T_a)$")
blk(51, 2, 20, 11, "Ageing_Interface", "FEC $=\\int|I|\\,dt\\,/\\,(2Q\\,SOH)$\nto ageing loop", dashed=True)
blk(78, 40, 21, 15, "Energy_Meters", "$E_{out}=\\int\\max(v_tI,0)\\,dt$\n$E_{in}=\\int\\max(-v_tI,0)\\,dt$\nround-trip efficiency")
blk(78, 22, 21, 13, "Measurement / logs", "To Workspace (1 s):\n$P, I, v_t$, SOC, $T$,\n$E_{in}, E_{out}$, loss, FEC")
blk(78, 6, 21, 11, "End_of_Charge", "stop when $t>8$ h\nand SOC $\\geq$ 1")
arr(17, 50, 25, 50, "$P$")
arr(45, 52, 52, 52, "$I$"); arr(52, 48.5, 45, 48.5, "$v_1$", dy=-1.4)
arr(35, 37.3, 35, 43, "$V_{oc}$", dx=2.8, dy=0); arr(35, 19.3, 35, 26, "SOC", dx=3.2, dy=0)
arr(44.3, 31, 52, 36, "$V_{oc}$", dy=0.6); arr(70.3, 37, 78, 45, "$v_t$", dx=-0.8, dy=0.8)
# SOH: to SOC_Counter and to Ageing_Interface; T_a: to Thermal (passes under the SOH wire)
ax.plot([17, 21, 21], [28, 28, 5], color="k", lw=0.7); arr(21, 14, 25, 14); ax.plot(21, 14, "ko", ms=2.2)
ax.plot([21, 48.5], [5, 5], color="k", lw=0.7); arr(48.5, 5, 51, 5)
ax.text(19, 30, "SOH", fontsize=6, ha="center", bbox=lab_bg)
# T_a wire, drawn in pieces so it hops (small arc) over the SOH wire at x = 23 and x = 48.5
ax.plot([17, 23, 23], [10, 10, 5.8], color="k", lw=0.7)
ax.plot([23, 23, 48.5, 48.5], [4.2, 0, 0, 4.2], color="k", lw=0.7)
ax.plot([48.5, 48.5], [5.8, 21], color="k", lw=0.7); arr(48.5, 21, 52, 21)
for xh in (23, 48.5):
    ax.add_patch(mp.Arc((xh, 5), 1.6, 1.6, theta1=-90, theta2=90, color="k", lw=0.7))
ax.text(36, 0, "$T_a$", fontsize=6, ha="center", va="center", bbox=lab_bg)
ax.text(36, 5, "SOH", fontsize=6, ha="center", va="center", bbox=lab_bg)
arr(70.3, 22, 78, 27, "$T$", dy=0.8); arr(71.3, 8, 78, 25, "FEC", dx=1.6, dy=-0.6)
ax.text(0.5, -9.5, "Conceptual drawing of rickshaw_pack_ecm.slx (built by code/matlab/s04b_simulink_pack.m): same subsystems, signals and "
        "equations; ode4, 1 s fixed step.\nSolid boxes: Simulink subsystems; dashed boxes: external inputs and the link to the ageing loop. "
        "The current $I$ also feeds the RC, terminal-voltage, SOC,\nthermal, ageing and energy blocks (wires omitted for clarity). "
        "A small arc marks wires that cross without connecting.", fontsize=5.6, color="k")
savefig(fig, "fig06d_simulink_architecture")

# ------------------------------------------------------------------ fig06e: actual exported Simulink diagrams
from matplotlib.image import imread
sub = ["Thevenin_RC", "Terminal_Voltage", "SOC_Counter", "Thermal"]
fig, ax = plt.subplots(2, 2, figsize=(7.4, 4.4), gridspec_kw=dict(height_ratios=[0.8, 1.0]))
for a, nm, lab in zip(ax.ravel(), sub, "abcd"):
    a.imshow(imread(os.path.join(FIG, "simulink", nm + ".png"))); a.axis("off")
    a.set_title(f"({lab}) {nm.replace('_', ' ')} subsystem", fontsize=8)
fig.tight_layout(); savefig(fig, "fig06e_simulink_subsystems")
