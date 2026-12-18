"""Step 23: SOC-at-rest effect on two further LFP/graphite cells (Kassem et al. 2012; Grolleau et al. 2014), compared with the fade model.

Source: M. Kassem et al., Calendar aging of a graphite/LiFePO4 cell, J. Power Sources 208 (2012) 296-305,
doi:10.1016/j.jpowsour.2012.02.068; read in full from the author manuscript, HAL hal-00876555v1.
LiFeBatt X1P 8 Ah cells, 27 cells (3 per condition), stored at 30/45/60 degC and 30/65/100% nominal SOC.
The figures below are transcribed from the text (Section 3.1, p. 5; Section 3.3 PITT, p. 13 of the HAL copy);
no data file is published. The erratum (J. Power Sources 217 (2012) 574, doi:10.1016/j.jpowsour.2012.06.069)
was read: it completes the acknowledgment only and changes no data. The published Section 3.1 is worded
differently from the HAL author version at least in its first paragraph; the values below are from the HAL version.

Two capacity measures are reported:
  * 1C capacity at 25 degC, same cell before and after storage (Fig. 2); storage 214-247 d at 45 degC and
    155-188 d at 60 degC, so the conditions were not checked at equal times;
  * low-rate (PITT) capacity at the end, compared with a separate fresh cell (Fig. 8), which carries the
    initial cell-to-cell spread.
Losses are % of initial capacity; a negative loss at 30 degC is the reported capacity increase.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")

loss_1c = {  # Section 3.1
    30: {30: -1.8, 65: -1.07, 100: -1.0},    # after 240 d (capacity increased)
    45: {30: 2.1, 65: 4.9, 100: 5.7},        # after 214-247 d
    60: {30: 18.1, 65: 23.7, 100: 26.9},     # after about 155-188 d
}
loss_pitt = {  # Section 3.3, against a fresh cell
    30: {30: 5.0, 65: 6.3, 100: 6.0},
    45: {30: 10.0, 65: 13.0, 100: 13.0},
    60: {30: 25.0, 65: 29.0, 100: 31.0},
}

with open(os.path.join(RES, "fade_fit.json")) as f:
    p_cal = json.load(f)["p_cal"]
s1, s2 = p_cal[2], p_cal[3]
soc_f = lambda s: 1 + s1 * s ** s2
model = {"100_30": soc_f(1.0) / soc_f(0.3), "65_30": soc_f(0.65) / soc_f(0.3), "100_50": soc_f(1.0) / soc_f(0.5)}

out = dict(
    source="Kassem et al. 2012, J. Power Sources 208, 296-305 (HAL hal-00876555v1)",
    loss_1c_pct=loss_1c, loss_pitt_pct=loss_pitt,
    ratio_1c_100_30={T: loss_1c[T][100] / loss_1c[T][30] for T in (45, 60)},
    ratio_1c_65_30={T: loss_1c[T][65] / loss_1c[T][30] for T in (45, 60)},
    ratio_pitt_100_30={T: loss_pitt[T][100] / loss_pitt[T][30] for T in (30, 45, 60)},
    model_ratio=model,
)
# Grolleau et al. 2014, J. Power Sources 255, 450-458, doi:10.1016/j.jpowsour.2013.11.098 (full text read).
# Same SIMCAL programme, a different commercial 15 Ah graphite/LFP cell, 30/45/60 degC x 30/65/100% SOC, >=450 d.
# Only values stated in the text are used (Section 3.1.1, 3.3, Table 5); nothing is read off the figures.
# At 60 degC: 20% capacity loss in "approximately 60 days" at 100% SOC and "100 days" at 30% SOC. The 30% cells
# drift to a lower effective SOC (fixed Ah reset), which the authors note.
# In the fade model q = a*Arr*(1+s1*SOC^s2)*t^z, equal loss is reached after t30/t100 = (f100/f30)^(1/z).
z = p_cal[4]
grolleau = dict(
    source="Grolleau et al. 2014, J. Power Sources 255, 450-458",
    days_to_20pct_60C={"100": 60, "30": 100},
    time_ratio_30_100_60C=100 / 60,
    model_time_ratio_30_100=model["100_30"] ** (1 / z),
    model_z=z,
    loss_30C_450d_pct_below=10,
    days_to_20pct_45C_100soc=450,
    thermal_cycling_err_pct=[-5, 3],
)
out["grolleau"] = grolleau

with open(os.path.join(RES, "kassem_soc.json"), "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
