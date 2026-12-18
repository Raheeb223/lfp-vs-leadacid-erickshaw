# lfp-vs-leadacid-erickshaw

**Degradation-aware comparison of LiFePO4 (LFP) and lead-acid batteries for battery-rickshaws (e-rickshaws, "easy-bikes") in Bangladesh: ageing models, pack simulation, life-cycle cost and uncertainty analysis.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![MATLAB](https://img.shields.io/badge/MATLAB%2FSimulink-R2023a-orange)

This repository contains the complete analysis pipeline behind a study of whether LFP batteries lower the life-cycle cost of Bangladeshi e-rickshaws, and how they should be sized and charged. Every number, table and figure in the study is regenerated from public data by the scripts here, with a fixed random seed.

## What the pipeline does

1. **Data audit.** Checks each dataset for internal consistency and for stress information that an ageing model can use.
2. **LFP fade model.** Fits a semi-empirical calendar + cycle capacity-fade model (Arrhenius temperature, SOC, DoD, C-rate and throughput dependence, with virtual-time superposition) to the public TUM LFP/graphite ageing data. The model is checked with:
   - leave-one-test-point-out cross-validation;
   - a test-point bootstrap;
   - throughput-only and square-root (TUM-type) benchmarks;
   - held-out dynamic profiles.
3. **External tests, without refitting.** The fade model is tested on LiFeYPO4 cells of another manufacturer (Sadil et al.) and on a 280 Ah prismatic LFP cell (University of Bath). A physics-based SEI check uses PyBaMM.
4. **Pack model.** A first-order Thevenin circuit model is identified on CALCE A123 data and scaled to a 16S pack, with a lumped thermal model, a road-load vehicle model and a synthetic urban duty cycle. A Simulink re-implementation, built entirely from a MATLAB script, verifies the Python code.
5. **Long-horizon ageing loop.** Weekly steps over 15 years in Dhaka's climate, for three overnight strategies: uncontrolled, scheduled (delayed) and two-stage charging, with an optional upper-SOC cap. Lead-acid life comes from a Palmgren-Miner cycle-life model (five-battery 6.0 kWh set, measured temperature rule).
6. **Cost and decision analysis.** Levelised cost of storage (LCOS) over 10 years and a grid-search optimum of pack size, DoD limit, upper-SOC limit and charging strategy. The primary result is a **break-even map** between LFP pack life and lead-acid set life: for any LFP pack life, the lead-acid set life at which the two cost the same. It needs neither an LFP fade multiplier nor the lead-acid ageing model. The robustness analysis covers:
   - Monte Carlo (N = 4000) and Sobol indices;
   - correlated-input scenarios;
   - break-even prices and lives;
   - a lead-acid evaluation against MIT laboratory data and against set lives reported in Bangladesh;
   - field-grade LFP scenarios (fade multiplier, or a non-fade service-life limit);
   - designs re-optimised for each sample;
   - hot-pack and daytime solar heating, activation-energy, discount-rate, derating, DoD-coefficient, operating-day and shift-length checks;
   - a slower on-arrival baseline and scheduled charging with a rest-SOC floor;
   - pack size chosen for minimum worst-case regret under uncertain demand, relabelled cells, LFP price, LFP-only extra costs and a driver cash-flow example.

## Main findings

- **Break-even, by set type.** Price and life are linked across the lead-acid sets sold, so the break-even is computed for each set type at its own price. An LFP pack has the lower 10-year LCOS if it lasts about 2.3 times as long as a five-battery flooded set (Monte Carlo median; 95% range about 1.4-4.2 times), i.e. 2.3-3.5 years for the reported 12-18-month sets; against cheap powder sets (8-12 months) it must last 5.2-7.8 years, and against branded batteries, if they last the 18-24 months sellers claim, 2.0-2.6 years. To first order the ratio follows from each set's price net of scrap and needs no fade model; within its listed range the LFP price matters less than lead-acid life, LFP cell quality and scrap value.
- **LFP life estimates disagree.** The survey anchor (4.4 years) and two tested cell types (about 5 and 8.5 years) meet the condition for flooded sets. Cells that age like those of a published e-rickshaw cycling test (end of life after about 780 equivalent full cycles at 25 degC) last only about 1.8 years in the Dhaka field model and beat only flooded sets that last less than about 9 months (95% range 5-15). The conclusion is therefore conditional on field LFP life.
- **The fade model did not transfer without refitting.** At 25-40 degC it under-predicted fade on three other cell types (x1.2, x1.5-1.7 and, under the e-rickshaw protocol of Bharathamani et al. 2025, x2.7-2.8), but over-predicted it at 45 degC; on the two datasets with full fade curves a throughput power law and the same form with fixed square-root exponents were more accurate. Absolute LFP life is therefore treated as uncertain.
- **Scheduled charging:**
  - extends modelled LFP life by a median 23% (11-45%) and lowers LCOS by 9% (3-20%), or 1.4% for nominal cells in the optimised design; against a slower 0.1C on-arrival charger the gains are 18% and 8%;
  - a 20% rest-SOC floor keeps almost all of the gain and protects aged packs from over-discharge;
  - the life gain falls to 12-14% with an SEI-only SOC dependence, and to zero if packs are retired for reasons other than fade;
  - it lowers a 50-vehicle station's peak from 57 to 25 kW. This is a load-shifting effect that does not depend on battery ageing.
- **Neither a DoD limit below 90% nor a top-of-charge cap lowered cost** under the fitted model. The data cannot resolve a DoD effect, so this is "not supported by the available data", not "proven irrelevant". The 5.0 kWh optimum is a boundary solution; under uncertain demand (3.0-4.4 kWh/day) a 6.0 kWh pack limits the worst-case cost penalty to 11-15%.

Monte Carlo shares of samples in which LFP is cheaper are reported in `results/` as secondary quantities. They depend on the sampled ranges and are not probabilities.
## Repository layout

```
code/                 analysis pipeline (Python); run_all.py runs every step in order
code/matlab/          Simulink pack model: build-and-run script and generated model
results/              JSON/CSV outputs holding every reported number; bootstrap parameter sets
data/README.md        where to download each dataset and where to put it
requirements.txt      Python dependencies
```

Figures are written to `paper/figs/`, which is created automatically.

## Installation

```bash
git clone https://github.com/Raheeb223/lfp-vs-leadacid-erickshaw.git
cd lfp-vs-leadacid-erickshaw
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.10 on Windows. PyBaMM is optional: without it, the SEI check is skipped and the stored results are used. MATLAB/Simulink R2023a is also optional: set `MATLAB=path/to/matlab` to run the Simulink step, otherwise it is skipped.

## Reproducing the results

1. Download the datasets into `data/raw/` as described in [data/README.md](data/README.md).
2. Run:

```bash
cd code
python run_all.py
```

The robustness step (`s10_robustness.py`) is the slowest, at about 10-15 minutes on a laptop. Each script can also be run on its own once its inputs exist in `results/`.

## Pipeline

| Script | Step |
| --- | --- |
| `s00_flow_diagram.py` | Method flow diagram |
| `s01_audit_gmp.py` | Data-quality audit of the GMP pack dataset |
| `s02_fit_fade.py` | Fade-model calibration, LOTPO cross-validation, throughput-only baselines, held-out profiles, bootstrap |
| `s02d_benchmark_sqrt.py` | Benchmark against the square-root (TUM-type) model form under the same cross-validation |
| `s02b_external_sadil.py` | External test, without refitting, on the Sadil et al. LiFeYPO4 cells |
| `s02c_external_bath280.py` | External test, without refitting, on a 280 Ah prismatic LFP cell |
| `s02e_external_bharathamani.py` | External test, without refitting, on the e-rickshaw cycling test of Bharathamani et al. (2025), from the numbers printed in the paper |
| `s03_ecm.py`, `check_r0.py` | Thevenin model identification and validation (CALCE A123) |
| `s03b_pybamm_sei.py` | Physics-based SEI check of the calendar term (optional, PyBaMM) |
| `s04_duty_cycle.py`, `packsim.py` | Synthetic duty cycle, vehicle model, pack circuit and thermal simulation |
| `matlab/s04b_simulink_pack.m` | Builds and runs the Simulink pack model; exports traces and subsystem diagrams |
| `s04c_simulink_figure.py` | Simulink versus Python comparison and model diagrams |
| `s04d_measured_cycle.py` | Check of the synthetic duty against the author's measured current log (`data/own_rickshaw/`, normal-operation run) |
| `lifesim.py`, `fade_model.py` | Vectorised weekly ageing and cost simulator; fade-model equations |
| `s05_scenarios_opt.py` | Deterministic scenarios, grid-search optimisation, station load |
| `check_soc_shape.py` | Scheduled charging with the SEI-only SOC dependence |
| `s06_uncertainty.py` | Monte Carlo and Sobol analysis |
| `s06b_correlation.py` | Monte Carlo with correlated inputs (Gaussian copula) |
| `s05c_leadacid_mit.py` | Lead-acid model compared with MIT sealed lead-acid cycling data |
| `s06c_leadacid_evidence.py` | Lead-acid scenarios anchored to reported lives and break-even lead-acid life |
| `s10_robustness.py` | Discount rate, hot packs, cycle-ageing activation energy, DoD optimum per bootstrap set, per-sample re-optimisation, lead-acid derating |
| `s11_breakeven_life_sobol.py` | Break-even lead-acid set life under uncertainty, Sobol with set-life input, DoD-coefficient threshold, operating days |
| `s12_review5.py` | Break-even map, e-rickshaw cycling-study reading, charging baselines and rest floor, solar heating, C-rate extrapolation, sizing regret, operating intensity, LFP price, relabelled cells, LFP-only costs, driver cash flow |
| `s13_model_comparison.py` | Calibration error, external error and complexity of the linear, power-law, square-root and proposed fade models on all external datasets |
| `s14_review6.py` | Low/typical/high operating scenarios, alternative lead-acid ageing rules, ownership-cost scenarios, charging under other conditions, probability under the observed transfer errors, separated uncertainty sources, cell-to-cell variation, resistance growth |
| `s15_review7.py` | Break-even by lead-acid set type (powder, flooded, branded) at each type's own price, voltage-matched pairs and voltage invariance of the circuit model, current log read at 60 V, temperature-aware fade multiplier, square-root form in the cost model, cost horizon and residual value |
| `s16_field_reports.py` | Published field reports used as external checks: Kathmandu price ratio and reported lead-acid lives (Gautam 2020), Pure Earth set |
| `s17_review8.py` | Measured against synthetic power distributions, spread of daily energy, pack-level resistance bounds, circuit-model errors |
| `s18_duty_scenarios.py` | Measured against synthetic current comparison figure; optimistic, central and conservative decision scenarios |
| `s19_ml_calendar.py` | Independent calendar test on the Stanford K2 and 228 Ah cells: refitted calendar term, Gaussian-process regression, SOC effect at a common storage time |
| `s20_quality_hust_socband.py` | HUST high-rate cycle test, data-based cell-quality distribution and its sensitivity to the cell groups admitted, SOC-penalty band from the K2 cells, service-life cases |
| `s21_duty_ml.py` | Data-driven check of the duty cycle on the measured current log: K-means current regimes, Markov and semi-Markov regime models, generated profiles, statistical comparison with the log and the synthetic cycle, propagation to LFP life, LCOS and break-even (generated profiles are resamplings, not measurements) |
| `s22_domain_contour.py` | Calibration domain against the rickshaw duty, conservative extrapolation beyond the longest tests, break-even contour of required LFP life against LFP price and lead-acid set life |
| `s08_breakeven_charging.py` | Break-even LFP price and life, tariff effect, charging feasibility |
| `s09_literature.py` | Literature database and comparison tables |
| `check_mc_corner.py` | Characterises the samples in which LFP is more expensive |
| `s07_summary.py`, `audit_numbers.py` | Collect headline numbers and recompute every reported number from `results/` |
| `verify_refs.py`, `verify_refs2.py` | Check reference metadata against Crossref (network access) |

## Limitations

- The fade model is calibrated on one 3 Ah cylindrical LFP cell. Without refitting it under-predicted fade on three other cell types under cycling (by factors of 1.2-2.8), over-predicted it at 45 C and over-predicted the cycle life of fast-charged cells, so absolute LFP lives are treated as uncertain.
- Modelled lives beyond 2.4 years extrapolate the longest calibration tests in time; a linear continuation beyond them shortens nominal lives by about a quarter (s22).
- The lead-acid cycle life is not fitted to e-rickshaw batteries. The laboratory data available (10 Ah standby batteries) cannot test it.
- The duty cycle is synthetic. It was checked against a single 72-minute current log from one vehicle, and profiles resampled from that log (s21) test only the current pattern, not speed, distance, load, temperature or a full day's energy.
- Battery temperature is modelled from monthly climate normals; solar loading is covered only by assumed offsets and a daytime profile.
- The rickshaw duty lies partly outside the calibration domain (mean rate about 0.09C), and the model has no knee, plating or resistance growth.
- The field evidence on both chemistries (a driver survey and a press report) is grey literature; this is why the primary result is a break-even rather than a verdict.

## Data and licences

The code is released under the [MIT License](LICENSE). The datasets keep their own licences (see [data/README.md](data/README.md)). They are not redistributed here; the MIT lead-acid data in particular has no stated licence and is used for analysis only.

## Citation

If you use this code, please cite it using the metadata in [CITATION.cff](CITATION.cff). A journal reference will be added on publication.

## Author

Raheeb Sadman, BRAC University, Dhaka, Bangladesh.
