"""Figure 1: method flow diagram (data -> models -> outputs), black and white."""
import matplotlib.patches as mp
from common import savefig, plt

fig, ax = plt.subplots(figsize=(7.4, 4.3))
ax.set_xlim(-1, 101); ax.set_ylim(-5, 52); ax.axis("off")


def box(x, y, w, h, text, dashed=False, fs=5.9):
    ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec="k",
                                   lw=0.8, ls=(0, (3, 2)) if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.3)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="k", shrinkA=0, shrinkB=0))


ax.text(13, 50.2, "Data (public + own log)", ha="center", fontsize=7.5, weight="bold")
ax.text(49, 50.2, "Models (this work)", ha="center", fontsize=7.5, weight="bold")
ax.text(86, 50.2, "Outputs", ha="center", fontsize=7.5, weight="bold")
FD = 5.0  # data-column font size
W = 27     # data-box width
# data boxes: (bottom edge, height, text, dashed); order chosen so that no two arrows cross
D = [(45.0, 3.6, "TUM LFP calendar ageing (calibration)\n17 test points, 0-60 °C, 0-100 % SOC", False),
     (40.4, 3.6, "TUM LFP cycle ageing (calibration)\n16 static tests; 2 PV profiles held out", False),
     (31.0, 8.4, "External cycling tests, no refitting\nSadil et al. LiFeYPO$_4$: 8 tests, 5-45 °C\n"
                 "Bath 280 Ah prismatic: 700 cycles, 1C\nAalborg 180 Ah: 3 cells, forklift, 35-45 °C\nBharathamani et al. e-rickshaw: 4 cells\n"
                 "HUST A123-type: 77 cells, about 2C", False),
     (24.8, 5.2, "External calendar tests, no refitting\nStanford K2: 80 cells, 24-85 °C, 50 and\n"
                 "100 % SOC; 228 Ah prismatic: 6 cells", False),
     (19.4, 3.6, "CALCE A123 LFP\nOCV (C/20), DST, US06, FUDS", False),
     (14.0, 3.6, "Measured rickshaw current (own)\n72 min, 1 Hz: check of duty cycle", False),
     (8.6, 3.6, "MIT sealed lead-acid: 18 batteries\ncheck of lead-acid model", False),
     (2.2, 4.6, "Prices, tariff, Dhaka climate;\nreported or claimed lives (press,\nsurveys, warranty)", False),
     (-3.4, 3.6, "GMP Lithium pack (Bangladesh)\n3000 cycle records", True)]
for y, h, t, dsh in D:
    box(0, y, W, h, t, dashed=dsh, fs=FD)
mid = [y + h / 2 for y, h, _, _ in D]
# models
box(36, 33, 27, 11, "Calendar + cycle fade model\nsuperposition, power laws, Arrhenius\nLOTPO-CV, bootstrap (n = 351)\n"
    "transfer test without refitting\nPyBaMM SEI check", fs=5.6)
box(36, 19, 22.5, 9, "1RC Thevenin model (pack)\nfit: DST; test: US06, FUDS\nvehicle + lumped thermal\nre-run in Simulink", fs=5.8)
box(36, 5.5, 27, 9, "Weekly ageing loop (15 y simulated)\nhourly SOC/temperature profile\nLFP vs lead-acid (Miner damage)")
box(36, -3.4, 27, 5.0, "Data-quality audit: excluded from\ncalibration and testing", dashed=True, fs=5.6)
# outputs
box(73, 33, 26, 11, "Fitted fade law (95 % CIs)\ncross-validated; tested on\n5 other cell types under cycling\n"
    "and 2 makers' calendar cells;\ncell-quality multipliers")
box(73, 19, 26, 9, "Break-even map: LFP vs\nlead-acid pack life\nLCOS over 10 y, cost per km")
box(73, 5.5, 26, 9, "Monte Carlo bands (N = 4000)\nSobol indices (16 384 runs)\nset types, ownership costs")
XL = W + 0.6   # right edge of data boxes (incl. pad)
XM = 35.4      # left edge of model boxes (incl. pad)
arrow(XL, mid[0], XM, 42.0); arrow(XL, mid[1], XM, 39.5); arrow(XL, mid[2], XM, 36.5); arrow(XL, mid[3], XM, 34.0)  # -> fade
arrow(XL, mid[4], XM, 25.5); arrow(XL, mid[5], XM, 22.5)                                                           # -> Thevenin
arrow(XL, mid[6], XM, 11.5); arrow(XL, mid[7], XM, 8.5)                                                            # -> loop
arrow(XL, mid[8], XM, -0.9)                                                                                        # -> audit
# fade law and ECM both feed the ageing loop (straight vertical arrows)
arrow(61.5, 32.4, 61.5, 15.1); ax.text(62.3, 23.5, "fade\nlaw", fontsize=5.2, va="center", ha="left", linespacing=1.1)
arrow(47.25, 18.4, 47.25, 15.1)
# outputs
arrow(63.6, 38.5, 72.4, 38.5); arrow(63.6, 12.0, 72.4, 22); arrow(63.6, 10.0, 72.4, 10.0)
savefig(fig, "fig01_method_flow")
