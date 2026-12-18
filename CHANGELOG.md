# Changelog

## v5.3: Grolleau et al. 2014 added; Kassem erratum checked (2026-12-18)

- Grolleau et al. 2014 (J. Power Sources 255, 450-458), full text supplied by the author: a 15 Ah graphite/LFP cell stored at 30/45/60 degC and 30/65/100% SOC. Only values stated in its text are used. At 60 degC, 20% loss took about 60 days at 100% SOC and 100 days at 30% SOC, a time ratio of 1.7; the fade model's SOC factor and time exponent give 2.9. At 30 degC all cells lost under 10% in 450 days, and the authors' fit gives SOC little influence below 30 degC.
- Main text (Sec. 4.2, charging-schedule limitation, Table 14, Limitations, Conclusion 3), S7 and the extended supplement now state that the SOC direction holds on three cell types, and that neither published test resolves the SOC effect near 30 degC.
- s23 adds the Grolleau values; the audit has 2 new checks (1008 Correct / 5 Minor / 0 Inconsistent).
- Kassem erratum (J. Power Sources 217, 574, doi:10.1016/j.jpowsour.2012.06.069) read: acknowledgment only, no data change. Kassem values are from the HAL author version, whose Section 3.1 wording differs from the published version.
- Pages: 45 / 22 / 52.

## v5.2: two sources added from full texts supplied by the author (2026-12-18)

- **Kassem et al. 2012** (J. Power Sources 208, 296-305; read in full from HAL hal-00876555v1). 27 LiFeBatt 8 Ah LFP/graphite cells stored at 30/45/60 degC and 30/65/100% SOC. New step `code/s23_kassem_soc.py` records the reported losses and computes the 100%/30% ratios: 2.7 (45 degC) and 1.5 (60 degC) from 1C capacity, 1.2-1.3 from end-of-test low-rate capacity; the model gives 1.67 (from the fitted s1, s2; 1.37 for 100%/50% reproduced). Added to Sec. 4.2 (SOC at rest), the charging-schedule limitation, Table 14, the Limitations and Conclusion 3, Supplementary S7 and the extended supplement. The claim that the 20-30% SOC end is tested only on the TUM cell was corrected accordingly. An erratum (J. Power Sources 217 (2012) 574) exists and was not read.
- **ILA report for UNEP, 2020** (inventory of lead-acid batteries in Bangladesh; read in full). Added to the life-evidence table: many drivers replace sets every 3-6 months (drivers' feedback, method not stated).
- Six audit checks added (1006 correct, 5 minor rounding, 0 inconsistent). Wording trims elsewhere, no claims changed, to keep the main paper at 45 pages. Supplementary 22 pages, extended supplement 52.
- Grolleau et al. 2014 still not read and not cited.

## v5.1: pre-submission consistency fixes (2026-12-18)

Page counts: main paper 45 (including references); Supplementary Material 22; extended supplement 51. Abstract 240 words. `code/audit_numbers.py`: 1000 Correct, 5 Minor rounding, 0 Inconsistent.

Inconsistencies fixed (no model result changed):
- Circuit parameters: Table S2 and Table E2 now state that 0.1745 and 0.0725 Ohm Ah are the fitted 0.164 and 0.068 Ohm times the measured cell capacity of 1.064 Ah (not the 1.1 Ah rating); the pack values (28.6 and 11.9 mOhm) are for the 5 kWh (97.7 Ah) pack the table is labelled for. The main text says the same.
- Demand scenarios: the text now states that the scenarios also change mass (430/560/690 kg), shift (6/8/10 h) and so distance (78/104/130 km), which is why 27.6/34.0/40.8 Wh/km give 2.1/3.5/5.3 kWh per operating day.
- 280 Ah cell temperature: Table 2 said "25-35 C chamber", which neither the dataset README nor the code supports. Replaced everywhere by the logged cell-surface (mid-face) temperature the model uses, block means 31-40 C.
- HUST over-prediction: the abstract said 3-10 times. Now "about 7 times (5.4-10)" from the clipped model (ratio 0.14, 0.10-0.18; 5.4 is 1/0.185 unrounded); the conclusion adds 2.9-7 times for the extrapolated C-rate variant.

Survey wording corrected: the 43.5-month LFP interval is the median of 4 answers (30, 33, 54, 54 months) from 5 LFP users among the 43 drivers surveyed (checked against the survey repository's README and CSV), not an interval that 43 drivers expected. Changed in the main text (four places) and Table E-lifeevid.

Reviewer-objection edits: abstract, contributions and highlights now lead with the transfer test; the base case states that a warranty is not an expected life and that the Delhi study does not report pack chemistry; the data-based quality distribution states equal group weighting and two single-cell groups; the duty-log limitation states the lead-acid set was near end of life.

Empty table cells filled with new computations (existing outputs reproduced exactly):
- Table chg, SOC-ratio rows: new `code/s20b_socband_table.py` (results/socband_table.json). S vs U0.1 and survey-anchored gains 10/16/23 and 14-13/21-18/35-25 %; the 1.37 row reproduces the base row and step 20's nominal gains.
- Table belife: step 20 now also writes `belife_fill` (uncontrolled MC break-even for the service-life, discount-rate and data-based rows; deterministic values for the discount-rate rows; deterministic at the data-based median multiplier 1.19, equal to the 280 Ah row). All other step-20 outputs unchanged (checked key by key).
- Table lifeevid: source cell of "measured LFP pack life" now points to the search in Section 2.
New audit checks for all of these (`audit_numbers.py`).

Layout: Figures 4 and 5 share one float; `\floatpagefraction` 0.9 (was 0.75); the calibration-domain table moved ahead of its paragraph; Discussion/Limitations/Conclusions shortened without changing claims; the bus-pack retirement sentence (ramirezmeyers2023, its only citation) removed. `build_docx.py` splits the shared float for pandoc.

Not added: Kassem et al. 2012, Grolleau et al. 2014 (DOIs verified on Crossref) and the UNEP lead-acid inventory, because their abstracts/text could not be read (HAL blocked, UNEP 403).

## v5: fix-v5 corrections and data-driven duty check (2026-12-18)

Page counts (pdflatex): main paper 45 (limit 45, including references); Supplementary Material 21; extended supplement 51 (`docs/extended_supplement/`). Abstract 248 words. `code/audit_numbers.py`: 942 Correct, 5 Minor rounding, 0 Inconsistent.

### Bug fix that changed printed numbers

| Item | Old | New | Cause |
|---|---|---|---|
| K2 100 %/50 % SOC loss ratios used for the gain band | 1.20–1.85 | 1.23–1.69 | `s20` used a hard-coded band that did not match the time-matched ratios of step 19 (Table S19: each cell's loss interpolated to the last time at which all ten cells of the pair were measured); `s20` now reads them from `ml_calendar.json` |
| Scheduling gain over the K2 band (MC median) | 11 / 20 / 40 % (8–15, 15–27, 30–52) | 12 / 20 / 34 % (9–18, 15–27, 26–45) | same; `s20` rerun |
| Same, deterministic nominal cells | 10 / 18 / 37 % | 12 / 18 / 32 % (data-based quality: 12 / 19 / 32 %) | same |
| Implied 100 %/25 % ratio | 1.42 / 1.77 / 2.62 | 1.48 / 1.77 / 2.38 | same |
| Design spread between K2 designs | "twofold" | 1.8-fold | same |

All other `s20` outputs reproduced exactly (8.0 y / 34 months / 74 %; service-life cases 10.4 / 15.5 / 20.5 months; HUST 1,142–2,689 cycles).

### fix-v5 items

- HUST, K2 P loss, life range (1.8–8.9 y), median life and counts reconciled across main text, supplement and extended supplement.
- Fig. 1 redrawn. "Field-anchored"/"field-reported" replaced by "reported"/"claimed" (all three documents).
- New Table `tab:qvar` (§4.11): cell-group variants of the data-based quality distribution — all 7 groups 1.19 (0.89–2.81), 8.0 y, 34 months, 74 %; without the calibration cell 1.19, 7.2 y, 32 months, 70 %; cycling tests only 1.70 (1.19–2.81), 4.9 y, 23 months, 53 %; uniform 1.0–2.5 for comparison 1.76, 4.2 y, 20.5 months, 52 %. Main-text conclusions unchanged.
- Charging-gain range for the deterministic cases stated with one definition. CC BY casing and Lam et al. DOI fixed. Highlights match the numbers. Publication years added to Table 1.
- Malformed `refs.bib` fragment (orphan fields after `canbat2026`, uncited) removed.

### New analyses

`code/s21_duty_ml.py` → `results/duty_ml.json`, `duty_ml_validation.csv`, `duty_ml_profiles.npz`, `fig_duty_ml`, `fig_duty_ml_life`:

| Result | Value |
|---|---|
| Log preprocessing | 4,320 s, 0 missing, 234 Hampel spikes, idle 21 %, integrated autocorrelation time 48 s (≈90 effective samples) |
| K-means regimes (pre-declared rule) | k = 6; silhouette 0.66–0.68 for k = 2–8 (continuous distribution, not distinct modes) |
| Markov order by BIC | first order (9,674; second order 10,447); homogeneity between halves rejected (p = 0.012); durations not geometric |
| Validation against block-bootstrap spread of the log (26 statistics) | semi-Markov 24/26, first-order Markov 22/26; KS 0.032 vs reference p95 0.070; synthetic cycle 0.29 |
| Propagation, shape only (3.54 kWh) | survey-anchored life 4.40 y (synthetic 4.38); break-even 19.6 months (unchanged) |
| Propagation, own energy (4.04 kWh/day, 3.84–4.26), packs sized | 4.44 y; 19.85 months (19.85–20.54); 14.8 months vs 3-y case |
| Same with fixed 5.12 kWh pack | 1.45 y (0.50–2.69); 7.0 months — a sizing effect |
| Sensitivity (k = 3–6, despiked, other generator) | ≤ 0.5 months |

`code/s22_domain_contour.py` → `results/domain_contour.json`, `fig_be_contour`:

| Result | Value |
|---|---|
| Calibration domain vs rickshaw duty | new Table `tab:domain` (§4.12); main extrapolation is in time (92 % of MC samples outlive the 2.4-y tests) |
| Linear continuation beyond the longest tests | nominal 12.2 → 9.2 y; survey-anchored break-even 19.6 → 18.9 months; with C-rate extrapolation and +2 K: 17.8 months |
| Break-even contour, LFP price × set life | at Tk 20,000 kWh⁻¹: 2.4 y (1.8–3.9) vs 12-month sets, 3.5 y (2.5–5.6) vs 18-month sets; at Tk 40,000: 5.7 and 9.9 y |

`lifesim.py`, `fade_model.py` and `packsim.py` gained optional arguments (linear continuation; discharge efficiency output); defaults reproduce every earlier result.

### Layout (to stay within 45 pages)

Moved to Supplementary Section S10 with values quoted in the text: fitted parameters (Table S14), measured vs synthetic duty (S15), deterministic scenarios (S16), Monte Carlo results (S17), end-of-life rules (S18), K2 SOC table (S19) and the uncertainty figure (Fig. S10). Duty-ML methods detail in Supplementary Section S8. Discussion, limitations and conclusions condensed without changing any claim.

### References added (Crossref-verified)

lin2003, silvas2016, peng2019, desineedi2020, chandrashekar2021, lloyd1982, kunsch1989, rousseeuw1987 (method claims from abstracts). Lee et al. 2025 (eTransportation) and Brady 2016 not cited: abstracts could not be obtained.

### Not done

- Repository DOI: needs an archived release (e.g. Zenodo) created by the author.
- JES abstract word limit not verified (author guide blocked to automated fetches); abstract kept at ≤ 250 words.

## v4.1: response to the five-weakness critique (2026-12-18)

No new simulations. Every new number was already in `results/`; two peak C-rate checks were added to `code/audit_numbers.py` (now 800 checks: 796 Correct, 4 pre-existing Minor rounding). Main paper 45 pages including references (was 43); supplement 14; extended supplement 51.

| Critique point | Change in `main.tex` |
|---|---|
| 1. Field validation | New Table `tab:duty` (§4.4). (a) Measured vs synthetic profile metrics, moved from extended Table E-dutycmp, with each metric's effect on the results. (b) What the single log cannot test (drivers/days/seasons, load/gradient/traffic, fleet 34 Wh/km, full day, 60 V case) and the bound used instead. Fixed-pack case now in the main text: at 4.04 kWh/day a 5.12 kWh pack reaches its usable-energy limit after 3.5 y. Limitation 3 now states the duty is not validated. Box 1 asks for multi-day logs from 5–10 vehicles. |
| 2. Transferability | Domain column (in/edge/out) added to `tab:valid`, plus e-rickshaw and 228 Ah rows. Discussion: inside the domain or at its edge, ratios span 0.47–2.8; outside, 0.14–14, so being in-domain did not ensure transfer. For the rickshaw duty, 70–74 % of the loss comes from the calendar term inside its domain. The 1.8–8.9 y range is labelled as deterministic at base inputs (1.8–8.5 y as MC medians) and called a sensitivity range, not a prediction, in the abstract, §4.10 and Table 11. Square-root form: no conclusion depends on the choice between the two forms. Abstract: "over-predicted at 40–45 °C" corrected to 45 °C. |
| 3. Lead-acid model | §4.9 renamed "Lead-acid model and reported lives" and reordered so it opens with the break-even's independence from the ageing rule. §4.6 states that no break-even row uses a modelled lead-acid life. Limitation 4 lists the mechanisms not modelled (PSOC, sulfation, stratification, incomplete charging, temperature). |
| 4. Economic inputs | "Kind" column (M measured / R reported / L listed / A assumed) added to `tab:inputs`, with a sentence that no price is measured. `tab:keyrob` caption now names the LFP-only pack risks; the warranty-covered case is marked as base. |
| 5. Literature | Reorganised into five themed paragraphs: LFP ageing; transfer between cells and chemistries; SOC at rest and charging schedules; three-wheeler duty (with lead-acid mechanisms); South Asian replacement economics. Eleven entries that were already in `refs.bib` but uncited are re-cited: dubarry2009, vetter2005, edge2021, amine2005, omar2014, preger2020, severson2019, ruetschi2004, delgado2020, reddy2017, stanchev2025. Their claims are kept general and were not re-read against the full texts in this round. |
| Layout | Four discount-rate rows of `tab:belife` moved into the text. Three figures narrowed. `tab:closest` and `tab:keyrob` moved earlier in the source to remove placeins gaps. |

## v4 restructure (branch `restructure-v4`, 2026-12-18)

Page counts (pdfinfo):

| Document | Before | After |
|---|---|---|
| Main paper | 35 | 43 (under the 45-page cap; not padded) |
| Supplementary Material | 51 | 14 |
| Extended supplement (repository) | — | 51 (`docs/extended_supplement/`) |

### New analyses (code/s20_quality_hust_socband.py → results/quality_hust_socband.json, hust_cells.csv, hust_validation.csv)

| Result | Value |
|---|---|
| HUST, 77 A123-type 1.1 Ah cells, 30 °C, about 2C (out of domain): measured / predicted cycles to own final loss, unchanged TUM model, C-rate clipped to 1C | 0.14 (0.10–0.18); every protocol group 0.12–0.16 |
| HUST, same, C-rate term extrapolated | 0.24 (0.14–0.35) |
| HUST, square-root form, C-rate clipped | 0.10 |
| Data-based cell-quality distribution (7 groups at ≤ 40 °C, equal weight): multiplier median (95 % range) | 1.19 (0.89–2.81); uniform range on the same samples 1.76 (1.04–2.46) |
| Median scheduled LFP life, data-based vs uniform | 8.0 y (1.7–14.3) vs 4.2 y (2.2–10.8) |
| Median break-even flooded-set life, data-based vs uniform | 34 months (6.7–95) vs 20.5 (8.1–66) |
| Share of samples with lower LFP LCOS, data-based vs uniform | 74 % vs 52 % |
| Data-based with the 45 °C tests added | 8.6 y; 37 months |
| Scheduling gain, K2 SOC ratio 1.20 / 1.37 / 1.85 (Monte Carlo median) | 11 / 20 / 40 % (95 % ranges 8–15, 15–27, 30–52) |
| Same, deterministic nominal cells | 10 / 18 / 37 % |
| Implied 100 %/25 % SOC ratio | 1.42 / 1.77 / 2.62 |
| Base case (3-year service life): break-even | 15.5 months (8.5–24); Delhi band 2–4 y: 10–20.5 months |
| Base case at 25 % / 40 % discount rate | 13.8 (7.8–21.5) / 12.2 (6.9–19.6) months |

### Results that moved or were reframed

| Item | Old | New |
|---|---|---|
| Base case for Table 9 | Survey-anchored ×1.76: 20 months (11–33) | 3-year warranty service life: 15.5 months (8.5–24); survey kept as a sensitivity case |
| Charging gain statement | 23 % median, "resting on one cell type's SOC dependence" | 23 % median; 11–40 % over the K2-measured 100/50 % SOC ratios; low-SOC end still rests on the TUM cell |
| SOC test claim | "no external dataset tests" resting SOC | K2 tests 50 vs 100 % SOC (ratio 1.20–1.85, model 1.37); 20–30 % not tested |
| Temperature pattern | "temperature dependence too steep" (all cells) | Sadil and 228 Ah over-predicted at 45 °C; K2 under-predicted at all temperatures; temperature-aware multiplier and "a constant multiplier errs against LFP" restricted to the Sadil cells |
| Pooling | "no cells from different studies were pooled" | true for the cost-model fade model; the independent calendar check refits on K2 + TUM |
| Gaussian-process material | One paragraph in the main text plus a supplement section | Two sentences in the main text; the hybrid (0.66 pp) is no better than the refitted physics term (0.60 pp) |
| External tests | "three other cell types" | Three other cell types under cycling, a fourth at high C-rate (HUST) and two makers' calendar cells (K2, 228 Ah) |
| Decision-scenario row "Base" | Base | Central (survey-anchored cells), to avoid confusion with the new base case |
| Highlight 5 | "Late-night charging gain (23 % modelled life) is a hypothesis needing SOC tests." | "Late-night charging adds 11–40 % of life over SOC effects measured on 80 cells." |

No previously printed number changed value. The full pipeline (`run_all.py`) was rerun; see the audit below.

### Material moved into the main paper

- Table S25 → new §4.6 "Evidence for battery life" (Table `tab:lifeevid`; Biswas et al. 2019 row added), with the Delhi interval comparison from S12.4.
- Table S24 → Discussion (Table `tab:evid`, updated for the new base case, the K2 SOC test and the 3.54 kWh check).
- Table S9 (fitted parameters) → §4.1 (Table `tab:params`).
- Key rows of Tables S13, S14, S17 and S19 → new Table `tab:keyrob`. Rows of Table S18 plus the K2 SOC band → new Table `tab:chg`.
- S14 → new §4.3 "Independent calendar data", with Table `tab:soc` (K2 SOC ratios; 228 Ah values in the caption).
- S12.1 (why the terms are added; external-test inputs; SEI check) → §3.2, condensed.
- S12.4 (ownership-cost items) → §3.6, condensed.
- S5 minimum dataset → Box 1 in the Discussion.
- New paragraph reconciling 3.54 kWh/day and the 6.0 kWh set with the 8–9 kWh reported per charge (Biswas et al. 2019; existing 8.4/9.0 kWh results).
- HUST added to Table 2 and to the external-test summary table.

### Supplement (51 → 14 pages)

Kept: index; S1 GMP audit; S2 Thevenin parameters and Simulink agreement; S3 correlated inputs; S4 fade fits and external-test details; S5 robustness tables; S6 uncertainty, cell-to-cell and mechanism tables; S7 condensed machine-learning detail; S8 an index of material moved to the repository. Every section appears in the contents list.

Moved to `docs/extended_supplement/` (E-numbered, unshortened): literature queries and Tables S1–S4/Fig. S1; Simulink diagrams and rebuild steps; field-campaign Table S8; duty/scenario figures; SOC/DoD/station material; MIT lead-acid data; S11/S12 further analyses, including the duplicated passages; the full machine-learning section.

### Code

- `code/ext_data.py`: the external-data loaders, moved out of `s19_ml_calendar.py` (behaviour unchanged).
- `code/safe_pickle.py`: an allow-list unpickler for the HUST pickles.
- `code/s20_quality_hust_socband.py`: the new analyses; added to `run_all.py`.
- `code/audit_numbers.py`: about 110 new checks covering every new number in the text.

### Citations

- Added Biswas et al. 2019, IJERT 8(6), doi:10.17577/IJERTV8IS060621. Its numbers were checked on the publisher page; the 26 % is computed from its Table I averages (584 → 431 min).
- **Not added:** Chowdhury et al. 2026 (Energy for Sustainable Development 94, 102055). The ScienceDirect page returned 403, so the article number, DOI and n = 150 could not be verified.

### Not changed

The generative-AI declaration and the §3.7 AI paragraph. Proposed wording is in `ai_statement_draft.md`.
