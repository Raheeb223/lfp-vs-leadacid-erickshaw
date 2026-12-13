"""Figure 1: method flow diagram (data -> models -> outputs), black and white."""
import matplotlib.patches as mp
from common import savefig, plt

fig, ax = plt.subplots(figsize=(7.4, 3.6))
ax.set_xlim(-1, 101); ax.set_ylim(-4, 47.5); ax.axis("off")


def box(x, y, w, h, text, dashed=False, fs=5.9):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec="k",
                                   lw=0.8, ls=(0, (3, 2)) if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.3)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="k", shrinkA=0, shrinkB=0))


ax.text(12, 45.6, "Data (public + own log)", ha="center", fontsize=7.5, weight="bold")
ax.text(47, 45.6, "Models (this work)", ha="center", fontsize=7.5, weight="bold")
ax.text(85.5, 45.6, "Outputs", ha="center", fontsize=7.5, weight="bold")
FD = 5.4  # data-column font size
BH, YS = 4.9, [38.4, 32.2, 26.0, 19.8, 13.6, 7.4, 1.2]   # data boxes: height and bottom edges (top to bottom)
# order chosen so that no two arrows cross: ageing data -> fade model; ECM / duty data -> Thevenin; inputs -> loop
box(0, YS[0], 25, BH, "TUM LFP calendar ageing\n17 test points, 0-60 °C, 0-100 % SOC", fs=FD)
box(0, YS[1], 25, BH, "TUM LFP cycle ageing\n16 static tests, 2 dynamic PV tests", fs=FD)
box(0, YS[2], 25, BH, "Sadil et al. LiFeYPO$_4$ cells (external)\n8 tests, CC vs WLTC, 5-45 °C", fs=FD)
box(0, YS[3], 25, BH, "CALCE A123 LFP\nOCV (C/20), DST, US06, FUDS", fs=FD)
box(0, YS[4], 25, BH, "Measured rickshaw current (own)\n72 min, 1 Hz: check of duty cycle", fs=FD)
box(0, YS[5], 25, BH, "Literature / market inputs\n34 Wh/km, tariff, prices, Dhaka T", fs=FD)
box(0, YS[6], 25, BH, "GMP Lithium pack (Bangladesh)\n3000 cycle records", dashed=True, fs=FD)
# models
box(34, 31, 28, 9, "Calendar + cycle fade model\nsuperposition, power laws, Arrhenius\nLOTPO-CV, bootstrap (n = 351)\nexternal test; PyBaMM SEI check")
box(34, 18.5, 22.5, 9, "1RC Thevenin model (pack)\nfit: DST; test: US06, FUDS\nvehicle + lumped thermal\nre-run in Simulink", fs=5.8)
box(34, 6, 28, 9, "Weekly ageing loop (15 y simulated)\nhourly SOC/temperature profile\nLFP vs lead-acid (Miner damage)")
box(34, -2.2, 28, 5.2, "Data-quality audit: excluded from\ncalibration and testing", dashed=True, fs=5.6)
# outputs
box(72, 31, 27, 9, "Fitted fade law (95 % CIs)\ncross-validated; tested on\n3 other cell types")
box(72, 18.5, 27, 9, "Break-even map: LFP vs\nlead-acid pack life\nLCOS over 10 y, cost per km")
box(72, 6, 27, 9, "Monte Carlo bands (N = 4000)\nSobol indices (16 384 runs)\nstation load vs 40 kW limit")
mid = [y + BH / 2 for y in YS]
XL = 25.6   # right edge of data boxes (incl. pad)
XM = 33.4   # left edge of model boxes (incl. pad)
arrow(XL, mid[0], XM, 38.0); arrow(XL, mid[1], XM, 35.5); arrow(XL, mid[2], XM, 33.0)        # -> fade model
arrow(XL, mid[3], XM, 25.0); arrow(XL, mid[4], XM, 22.5)                                      # -> Thevenin
arrow(XL, mid[5], XM, 20.0); arrow(XL, mid[5], XM, 10.5)                                      # -> Thevenin and loop
arrow(XL, mid[6], XM, 0.6)                                                                    # -> audit
# fade law and ECM both feed the ageing loop (straight vertical arrows)
arrow(59.5, 30.4, 59.5, 15.6); ax.text(60.3, 23, "fade\nlaw", fontsize=5.2, va="center", ha="left", linespacing=1.1)
arrow(45.25, 17.9, 45.25, 15.6)
# outputs
arrow(62.6, 35.5, 71.4, 35.5); arrow(62.6, 12.5, 71.4, 21); arrow(62.6, 10.5, 71.4, 10.5)
savefig(fig, "fig01_method_flow")
