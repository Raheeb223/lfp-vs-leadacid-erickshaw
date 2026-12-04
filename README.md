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
5. **Long-horizon ageing loop.** Weekly steps over 15 years in Dhaka's climate, for uncontrolled versus scheduled (delayed overnight) charging. Lead-acid life comes from a Palmgren-Miner cycle-life model.
6. **Cost and decision analysis.** Levelised cost of storage (LCOS) over 10 years and a grid-search optimum of pack size, DoD limit and charging strategy. The robustness analysis covers:
   - Monte Carlo (N = 4000) and Sobol indices;
   - correlated-input scenarios;
   - break-even prices and lives;
   - a lead-acid evaluation against MIT laboratory data;
   - a scenario in which both technologies are anchored to field evidence;
   - designs re-optimised for each sample;
   - hot-pack, activation-energy, discount-rate and derating checks.

## Main findings

- **Scheduled charging is a robust lever.** Resting the pack at low SOC after the shift and finishing the charge just before departure:
  - extends LFP life by a median of 23% (11-45%), or 12-14% if high SOC matters only as much as an SEI-only physics model predicts;
  - lowers the peak load of a 50-vehicle station from 57 to 25 kW.
- **A DoD limit is not an effective lever for LFP in this duty.** A limit below 90% raised cost for every one of the 351 bootstrap parameter sets.
- **The LFP versus lead-acid cost ranking is not robust.** It depends mainly on two poorly known quantities: the real cycle life of e-rickshaw lead-acid batteries and the quality of LFP cells in local packs.
  - With the models' lives and fixed designs, LFP is cheaper in 88% of samples, or 65% when both designs are re-optimised for each sample.
  - With both technologies anchored to the lives reported in the field, it is cheaper in about half.
  - With field-grade LFP cells, lead-acid breaks even if a set lasts 18-23 months.

These shares are shares of scenarios within the sampled input ranges, not probabilities.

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
| `s03_ecm.py`, `check_r0.py` | Thevenin model identification and validation (CALCE A123) |
| `s03b_pybamm_sei.py` | Physics-based SEI check of the calendar term (optional, PyBaMM) |
| `s04_duty_cycle.py`, `packsim.py` | Synthetic duty cycle, vehicle model, pack circuit and thermal simulation |
| `matlab/s04b_simulink_pack.m` | Builds and runs the Simulink pack model; exports traces and subsystem diagrams |
| `s04c_simulink_figure.py` | Simulink versus Python comparison and model diagrams |
| `s04d_measured_cycle.py` | Check of the synthetic duty against a measured current log (log not included) |
| `lifesim.py`, `fade_model.py` | Vectorised weekly ageing and cost simulator; fade-model equations |
| `s05_scenarios_opt.py` | Deterministic scenarios, grid-search optimisation, station load |
| `check_soc_shape.py` | Scheduled charging with the SEI-only SOC dependence |
| `s06_uncertainty.py` | Monte Carlo and Sobol analysis |
| `s06b_correlation.py` | Monte Carlo with correlated inputs (Gaussian copula) |
| `s05c_leadacid_mit.py` | Lead-acid model compared with MIT sealed lead-acid cycling data |
| `s06c_leadacid_evidence.py` | Field-anchored lead-acid scenarios and break-even lead-acid life |
| `s10_robustness.py` | Discount rate, hot packs, cycle-ageing activation energy, DoD optimum per bootstrap set, per-sample re-optimisation, lead-acid derating |
| `s08_breakeven_charging.py` | Break-even LFP price and life, tariff effect, charging feasibility |
| `s09_literature.py` | Literature database and comparison tables |
| `check_mc_corner.py` | Characterises the samples in which LFP is more expensive |
| `s07_summary.py`, `audit_numbers.py` | Collect headline numbers and recompute every reported number from `results/` |
| `verify_refs.py`, `verify_refs2.py` | Check reference metadata against Crossref (network access) |

## Limitations

- The fade model is calibrated on one 3 Ah cylindrical LFP cell. On every other cell tested it under-predicted fade (by factors of 1.2-1.7), so absolute LFP lives are treated as uncertain.
- The lead-acid cycle life is not fitted to e-rickshaw batteries. The laboratory data available (10 Ah standby batteries) cannot test it.
- The duty cycle is synthetic. It was checked against a single 72-minute current log.
- Battery temperature is modelled from monthly climate normals; hot-pack cases are covered only by uniform offsets.

## Data and licences

The code is released under the [MIT License](LICENSE). The datasets keep their own licences (see [data/README.md](data/README.md)). They are not redistributed here; the MIT lead-acid data in particular has no stated licence and is used for analysis only.

## Citation

If you use this code, please cite it using the metadata in [CITATION.cff](CITATION.cff). A journal reference will be added on publication.

## Author

Raheeb Sadman, BRAC University, Dhaka, Bangladesh.
