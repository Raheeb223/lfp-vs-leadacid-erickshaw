# Data

Raw public datasets are **not** included in this repository (the authors' own rickshaw log is; see below). Most are large (about 3.4 GB in total), and some licences do not allow redistribution. Download each dataset from its source, verify it, and place it under `data/raw/` as shown below. The scripts never modify raw files. Processed copies are written to `data/processed/` on the first run.

| Folder under `data/raw/` | Dataset | Source | Licence | Files used |
| --- | --- | --- | --- | --- |
| `tum_kxh42bfgtj/` | TUM calendar ageing, Sony/Murata US26650FTC1 LFP/graphite (Naumann et al., *J. Energy Storage* 17, 2018) | [doi:10.17632/kxh42bfgtj.1](https://doi.org/10.17632/kxh42bfgtj.1) | CC BY 4.0 | `DischargeCapacity.xlsx`, `ResistanceR_DC10s.xlsx` |
| `tum_6hgyr25h8d/` | TUM cycle ageing, same cell (Naumann et al., *J. Power Sources* 451, 2020) | [doi:10.17632/6hgyr25h8d.1](https://doi.org/10.17632/6hgyr25h8d.1) | CC BY 4.0 | `*_Capacity_CC_CV_FEC.mat`, `Loadcollectives_Capacity_CC_CV_{FEC,Time}.mat`. Rename the degree sign in file names to `deg`. |
| `sadil_47v5zdg4tw/` | Sadil et al. LiFeYPO4 cycle ageing, CC vs WLTC (*Batteries* 8, 2022) | [doi:10.17632/47v5zdg4tw.1](https://doi.org/10.17632/47v5zdg4tw.1) | CC BY 4.0 | `Data preevaluated_release.xlsx`, saved as `Data_preevaluated_release.xlsx` |
| `bath280_zenodo20813753/aging/LIC_aging/` | University of Bath 280 Ah prismatic LFP ageing (Gray and Vagg, TEMPEST project) | [doi:10.5281/zenodo.20813753](https://doi.org/10.5281/zenodo.20813753) | CC BY 4.0 | `aging.zip`, extracted: `LIC_aging_data.csv`, `LIC_aging_analysed.csv`, `LIC_aging_readme.txt` |
| `mit_sla_kumar2019/x/` | MIT sealed lead-acid cycling, 18 batteries of 12 V 10 Ah (Kumar, 2019) | [MIT DSpace record](https://dspace.mit.edu/entities/product/d007ce76-05e7-4fb5-abc5-7172bb61c254) | None stated: analysis only, do not redistribute | `extreme_cycle_data.zip`, extracted (30 CSV files) |
| `calce/` | CALCE A123 APR18650M1A: OCV and DST/US06/FUDS at 25 and 40 °C | [calce.umd.edu/battery-data](https://calce.umd.edu/battery-data) | Research use with citation | `A123_OCV25-20120905.zip`, `A123_DST-US06-FUDS-25.zip`, `A123_DST-US06-FUDS-40.zip`, extracted next to the zips |
| `gmp/` | GMP Lithium 25.6 V 40 Ah pack, 3000 cycle records (Bangladesh) | [doi:10.17632/k675pxrd83.2](https://doi.org/10.17632/k675pxrd83.2) | CC BY 4.0 | `GMP_LFP_40Ah_3000Cycle.csv` (used only for the data-quality audit) |


Notes:

- The checksums published by each repository (SHA-256 or MD5) were verified on download (2026-12-04).
- Only the per-cycle summary of the Sadil et al. data is needed; the 1.2 GB raw time series is not.
- The first runs of `s02c_external_bath280.py` and `s05c_leadacid_mit.py` reduce the 1.1 GB and 2.4 GB raw logs to small processed CSV files.
- The GMP dataset did not pass the data-quality audit (`s01_audit_gmp.py`): it carries no usable information on how fade depends on depth of discharge or temperature. It is therefore not used for calibration or validation. This finding concerns only its suitability for ageing-model calibration.

## Included: authors' e-rickshaw current log

`data/own_rickshaw/normal_operation_current_1hz.csv` is the battery-current log of one normal-operation test run of an e-rickshaw, recorded by the authors: the battery current was measured with a clamp meter on the battery cable while the rickshaw was running, the meter display was recorded with a mobile phone, and the readings were logged at 1 s intervals (4320 s = 72 min; no voltage, speed or temperature channels). Columns: `time_s`, `current_A` (as measured), `corrected_current_A` (readings of 0.85 A or less set to 0, motor off) and `state` (Driving / Not driving). Only the normal-operation run is released; it is used by `code/s04d_measured_cycle.py`. Released under the repository licence.
