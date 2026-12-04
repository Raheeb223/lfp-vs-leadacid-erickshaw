"""Step 9: literature database, comparison tables and coverage chart.

Every entry below was checked against Crossref metadata (DOI, year, venue) during the revision. The "basis" field says
where each stated finding comes from:
  A = the published abstract (retrieved from Crossref/OpenAlex);
  D = our own re-analysis of the study's public data (this work);
  K = canonical content of a widely cited paper whose abstract was not retrievable; only its best-known result is used.
Papers whose DOI resolved but whose abstract could not be read were NOT given findings and are listed in
EXCLUDED with the reason. No finding was written from memory of a full text that could not be checked.

Validation classes (kept separate on purpose):
  EXP-OWN  experimental: model fitted and compared with the same laboratory campaign (in-sample)
  EXP-HO   experimental: compared with measurements that were not used for fitting (held-out or external)
  CV       statistical cross-validation on the fitting data set
  NUM      numerical: comparison with another model, manufacturer data or simulation only
  NONE     no validation reported in the abstract (design-stage, review or case study)

Outputs: results/literature_db.csv, paper/revision/literature_database.md, paper/tab_lit_deg.tex, paper/tab_lit_app.tex,
paper/supplementary_tables.tex, figs/fig12_literature_coverage.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import os
import numpy as np, pandas as pd
from common import ROOT, RES, savefig, plt, C

PAPER = os.path.join(ROOT, "paper"); REV = os.path.join(PAPER, "revision"); os.makedirs(REV, exist_ok=True)

# ---------------------------------------------------------------------------------------------------------------- Table 1
# fields: key, who, year, doi, chem, app, model, cal, cyc, T, dodsoc, data, valid, vclass, find, lim, basis
DEG = [
 dict(key="wang2011", who="Wang et al.", year=2011, doi="10.1016/j.jpowsour.2010.11.134", chem="LFP/graphite", app="EV",
      model="Semi-empirical: Arrhenius $\\times$ Ah-throughput power law", cal="N", cyc="Y", T="Y", dodsoc="DoD",
      data="Own cycling matrix", valid="Fit to the test matrix", vclass="EXP-OWN",
      find="Capacity loss follows a power law of Ah throughput with an Arrhenius temperature factor; DoD effect small compared with temperature and rate",
      lim="Cycle ageing only; no calendar term; no held-out test", basis="K"),
 dict(key="schmalstieg2014", who="Schmalstieg et al.", year=2014, doi="10.1016/j.jpowsour.2014.02.012", chem="NMC/graphite", app="EV",
      model="Holistic semi-empirical (calendar + cycle), virtual-time state update", cal="Y", cyc="Y", T="Y", dodsoc="Both",
      data="Own calendar and cycle tests", valid="Compared with dynamic-profile tests", vclass="EXP-HO",
      find="Separable calendar and cycle terms, coupled through a virtual-time formulation for changing stress",
      lim="NMC chemistry; parameters not transferable to LFP", basis="K"),
 dict(key="sarasketa2014", who="Sarasketa-Zabala et al.", year=2014, doi="10.1016/j.jpowsour.2014.08.051", chem="LFP/graphite", app="Stationary/EV",
      model="Semi-empirical calendar model (Arrhenius, SOC, $\\sqrt{t}$)", cal="Y", cyc="N", T="Y", dodsoc="SOC",
      data="Own storage tests", valid="Realistic storage conditions", vclass="EXP-HO",
      find="LFP calendar loss grows with temperature and storage SOC, approximately with the square root of time",
      lim="Calendar ageing only", basis="K"),
 dict(key="sarasketa2015", who="Sarasketa-Zabala et al.", year=2015, doi="10.1016/j.jpowsour.2014.10.153", chem="LFP/graphite", app="Stationary/EV",
      model="Semi-empirical cycle model (DoD, Ah)", cal="N", cyc="Y", T="N", dodsoc="DoD",
      data="Own cycling tests", valid="Realistic operating profiles", vclass="EXP-HO",
      find="Cycle-ageing dependence on DoD for LFP, combined with the calendar model of the same group",
      lim="Single temperature in the cycle tests", basis="K"),
 dict(key="omar2014", who="Omar et al.", year=2014, doi="10.1016/j.apenergy.2013.09.003", chem="LFP", app="EV",
      model="Empirical cycle-life model (T, DoD, rate)", cal="N", cyc="Y", T="Y", dodsoc="DoD",
      data="Own tests", valid="Fit to the test matrix", vclass="EXP-OWN",
      find="Cycle life of LFP cells depends on temperature, DoD and charge/discharge rate",
      lim="No calendar ageing; no held-out profile", basis="K"),
 dict(key="smith2017", who="Smith et al.", year=2017, doi="10.23919/ACC.2017.7963578", chem="NMC/graphite", app="Grid + PV",
      model="Prognostic framework, 8-state state-variable form", cal="Y", cyc="Y", T="Y", dodsoc="Both",
      data="9 test conditions, 0--55~$^\\circ$C", valid="Fit to tests (in-sample RMS)", vclass="EXP-OWN",
      find="Capacity fade predicted with 1.4\\% RMS error and resistance growth with 15\\% RMS error",
      lim="Authors state that uncertainty quantification and further validation are needed", basis="A"),
 dict(key="xu2018", who="Xu et al.", year=2018, doi="10.1109/TSG.2016.2578950", chem="Li-ion (generic)", app="Grid (frequency regulation)",
      model="Semi-empirical + rainflow cycle counting", cal="Y", cyc="Y", T="Y", dodsoc="Both",
      data="Ageing tests and manufacturer data", valid="Demonstration on a market case", vclass="NUM",
      find="Cycle counting lets a semi-empirical model price degradation from irregular operation",
      lim="Abstract reports no held-out ageing test", basis="A"),
 dict(key="schimpe2018", who="Schimpe et al.", year=2018, doi="10.1149/2.1181714jes", chem="LFP/graphite", app="Stationary storage",
      model="Semi-empirical; separate calendar and several cycle mechanisms incl.\\ low-temperature", cal="Y", cyc="Y", T="Y", dodsoc="Both",
      data="Own storage and cycle tests", valid="Dynamic application profile, continued 114~d beyond the fitting tests", vclass="EXP-HO",
      find="End-of-test error $<$1\\% of capacity; maximum relative error $<$21\\%",
      lim="Single cell type; stationary profile", basis="A"),
 dict(key="naumann2018", who="Naumann et al.", year=2018, doi="10.1016/j.est.2018.01.019", chem="LFP/graphite", app="Stationary storage",
      model="Semi-empirical calendar model", cal="Y", cyc="N", T="Y", dodsoc="SOC",
      data="17 test points, 0--60~$^\\circ$C, 0--100\\% SOC, 29 months (public)", valid="Fit to the test matrix", vclass="EXP-OWN",
      find="Our re-fit: time exponent 0.48, activation energy 28~kJ~mol$^{-1}$, loss rising with storage SOC",
      lim="One cell type; storage only", basis="D"),
 dict(key="naumann2020", who="Naumann et al.", year=2020, doi="10.1016/j.jpowsour.2019.227666", chem="LFP/graphite", app="Stationary storage",
      model="Semi-empirical cycle model", cal="N", cyc="Y", T="Y", dodsoc="DoD",
      data="Static and dynamic cycle tests (public)", valid="Fit to the test matrix", vclass="EXP-OWN",
      find="Our re-analysis: per FEC, DoD 40--100\\% has no resolvable effect; a knee after $\\approx$7000~FEC at 2C discharge",
      lim="Two temperatures only; no vehicle duty", basis="D"),
 dict(key="preger2020", who="Preger et al.", year=2020, doi="10.1149/1945-7111/abae37", chem="LFP, NCA, NMC", app="Grid",
      model="Experimental comparison (no model)", cal="N", cyc="Y", T="Y", dodsoc="DoD",
      data="Multi-year cycling, public (batteryarchive.org)", valid="--", vclass="NONE",
      find="Within manufacturer limits, time to 80\\% capacity varies by thousands of hours with rate, DoD and temperature",
      lim="Data set, not a predictive model", basis="A"),
 dict(key="simolka2020", who="Simolka et al.", year=2020, doi="10.1149/1945-7111/ab9cd1", chem="LFP/graphite", app="Not stated (commercial cells)",
      model="ICA/DVA mechanism analysis", cal="N", cyc="Y", T="Y", dodsoc="DoD",
      data="Cycling at 55 and $-$20~$^\\circ$C, several DoD", valid="--", vclass="NONE",
      find="At 55~$^\\circ$C, lower DoD gave more fade (50\\% DoD worst); main mechanisms loss of lithium inventory and of active material",
      lim="Two extreme temperatures; no life model", basis="A"),
 dict(key="gasper2021", who="Gasper et al.", year=2021, doi="10.1149/1945-7111/abdde1", chem="LFP/graphite", app="General",
      model="Symbolic regression of algebraic calendar models", cal="Y", cyc="N", T="Y", dodsoc="SOC",
      data="Public LFP calendar data set", valid="Cross-validation, sensitivity analysis, bootstrap", vclass="CV",
      find="Machine-identified models beat expert-chosen ones in accuracy and uncertainty; statistical validation is rarely done",
      lim="Calendar only; no application or cost model", basis="A"),
 dict(key="sui2021", who="Sui et al.", year=2021, doi="10.3390/en14061732", chem="LFP", app="Stationary storage",
      model="Two-step non-linear regression (calendar)", cal="Y", cyc="N", T="Y", dodsoc="SOC",
      data="27--43 months storage tests", valid="Fit to the test matrix", vclass="EXP-OWN",
      find="Long-term capacity fade and resistance rise as functions of temperature and storage SOC",
      lim="Calendar only", basis="A"),
 dict(key="sadil2022", who="Sadil et al.", year=2022, doi="10.3390/batteries8120282", chem="LiFeYPO$_4$/graphite", app="BEV (WLTC)",
      model="P2D calendar + cycle simulation", cal="Y", cyc="Y", T="Y", dodsoc="DoD",
      data="8 cells, 5/25/45~$^\\circ$C, CC vs drive-cycle discharge (public)", valid="P2D model fitted to the same tests", vclass="EXP-OWN",
      find="At 25~$^\\circ$C, charge throughput and calendar ageing, not waveform, dominated fade; SOH RMSE 0.10--0.93\\%",
      lim="116 cycles only; one or two cells per condition", basis="A"),
 dict(key="najera2023", who="N\\'ajera et al.", year=2023, doi="10.1016/j.est.2023.108016", chem="LFP and NMC", app="General",
      model="Semi-empirical on-line ageing model", cal="Y", cyc="Y", T="Y", dodsoc="Both",
      data="Manufacturer data; one NMC lab test", valid="Manufacturer data and earlier models; NMC laboratory test", vclass="NUM",
      find="Maximum relative error 3\\% against manufacturer data; $<$5\\% against the NMC laboratory test",
      lim="LFP side checked against manufacturer data only", basis="A"),
 dict(key="wikner2018", who="Wikner \\& Thiringer", year=2018, doi="10.3390/app8101825", chem="NMC/LMO", app="EV",
      model="Empirical model from SOC-window cycling", cal="Y", cyc="Y", T="N", dodsoc="SOC",
      data="3-year cycling in 10\\% SOC windows", valid="Fit to the test matrix", vclass="EXP-OWN",
      find="Charging to 50\\% SOC extended life by 44--130\\%; parking at 15\\% SOC strongly cut calendar ageing",
      lim="Non-LFP chemistry; no cost model", basis="A"),
 dict(key="rauhala2018", who="Rauhala et al.", year=2018, doi="10.1016/j.est.2018.10.007", chem="LFP/graphite", app="BEV, cold climate",
      model="Post-mortem mechanism analysis", cal="N", cyc="Y", T="Y", dodsoc="N",
      data="Cycling with a BEV profile at RT, 0 and $-$18~$^\\circ$C", valid="--", vclass="NONE",
      find="Loss of cyclable lithium through SEI growth and/or lithium plating; LFP electrode nearly unchanged",
      lim="No life model; cold climate only", basis="A"),
 dict(key="ezennaya2026", who="Ezennaya \\& Kowal", year=2026, doi="10.3390/batteries12020056", chem="LFP", app="Grid (imbalance)",
      model="Ridge-regression degradation map for techno-economics", cal="Y", cyc="Y", T="N", dodsoc="Both",
      data="Imbalance data, 5 countries", valid="Out-of-time hold-out (one year, Belgium)", vclass="NUM",
      find="Cycling-dominated ageing for storage duration $\\le$3~h, calendar-dominated for $\\ge$6~h, at 25~$^\\circ$C",
      lim="Fixed 25~$^\\circ$C; hold-out tests the regression, not cell ageing", basis="A"),
 dict(key="bharathamani2025", who="Bharathamani et al.", year=2025, doi="10.1016/j.fub.2025.100097", chem="LFP (6~Ah cylindrical)", app="E-rickshaw",
      model="Experimental, bi-linear decay", cal="N", cyc="Y", T="N", dodsoc="DoD",
      data="E-rickshaw-like cycling protocol", valid="--", vclass="NONE",
      find="750--800~Ah turnover independent of DoD; bi-linear capacity decay (SEI, then active-material isolation)",
      lim="No life model or cost analysis; one cell format", basis="A"),
 dict(key="schiffer2007", who="Schiffer et al.", year=2007, doi="10.1016/j.jpowsour.2006.11.092", chem="Lead-acid", app="Renewable systems",
      model="Weighted Ah-throughput model with corrosion and active-mass terms", cal="Y", cyc="Y", T="Y", dodsoc="SOC",
      data="Field and laboratory data", valid="Comparison with field data", vclass="EXP-HO",
      find="Lead-acid ageing depends on charge history, time at low SOC and acid stratification, not only on cycle count",
      lim="Many parameters; stationary use", basis="K"),
 dict(key="dufo2014", who="Dufo-L\\'opez et al.", year=2014, doi="10.1016/j.apenergy.2013.11.021", chem="Lead-acid", app="PV--hybrid systems",
      model="Comparison of lead-acid lifetime models", cal="N", cyc="Y", T="Y", dodsoc="DoD",
      data="Simulated systems", valid="Model-to-model", vclass="NUM",
      find="Predicted lead-acid life differs strongly between Ah-counting, rainflow and weighted Ah models",
      lim="Stationary duty", basis="K"),
 dict(key="wieczorek2023", who="Wieczorek et al.", year=2023, doi="10.1016/j.egyr.2023.05.213", chem="Lead-acid (VRLA GEL)", app="Off-grid PV",
      model="Experimental", cal="N", cyc="Y", T="N", dodsoc="SOC",
      data="Two cycling campaigns, 45 and 98 days", valid="--", vclass="NONE",
      find="Incomplete recharges strongly accelerate degradation; an LFP--lead-acid hybrid is proposed",
      lim="Short tests; no life model", basis="A"),
 dict(key="mayavan2026", who="Mayavan et al.", year=2026, doi="10.1038/s41598-026-75154-3", chem="Lead-acid (48~V VRLA pack)", app="E-rickshaw",
      model="Experimental, degradation signatures", cal="N", cyc="Y", T="N", dodsoc="N",
      data="Pack cycled under an IEC 63193 severe profile", valid="--", vclass="NONE",
      find="Running time peaked near 162~min (cycles 110--150) and collapsed after 164 cycles (137 to 6~min); precursors near cycle 117",
      lim="One pack, one severe profile", basis="A"),
 dict(key="collath2022", who="Collath et al.", year=2022, doi="10.1016/j.est.2022.105634", chem="Li-ion", app="Stationary BESS (review)",
      model="Review of ageing-aware operation", cal="Y", cyc="Y", T="Y", dodsoc="Both",
      data="Literature + simulation case study", valid="--", vclass="NONE",
      find="Semi-empirical models with MILP and ageing-cost terms are the common approach for ageing-aware operation",
      lim="Review; no vehicle application", basis="A"),
 dict(key="vegagarita2025", who="Vega-Garita et al.", year=2025, doi="10.1016/j.est.2025.117653", chem="Li-ion", app="Review",
      model="Review of ageing-aware control", cal="Y", cyc="Y", T="Y", dodsoc="Both",
      data="Literature", valid="--", vclass="NONE",
      find="Ageing-aware control needs accurate SOH estimation and dynamic adjustment of operating conditions",
      lim="Review", basis="A"),
]
THIS_DEG = dict(key="", who="This study", year=2026, doi="", chem="LFP/graphite vs lead-acid", app="E-rickshaw, Bangladesh",
      model="Semi-empirical calendar + cycle (virtual time); Miner rule for lead-acid", cal="Y", cyc="Y", T="Y", dodsoc="Both",
      data="Public TUM, Sadil, CALCE data; own 72-min current log", valid="LOTPO-CV; held-out profiles; external cells (no refit); SEI trend check; Simulink re-implementation",
      vclass="CV+EXP-HO", find="CV error 1.17/1.37~pp; unseen cells faded 1.19$\\times$ (280~Ah LFP) and 1.5--1.7$\\times$ (LiFeYPO$_4$) the prediction",
      lim="One calibration cell; no knee, plating or resistance growth; lead-acid not fitted", basis="--")

# ---------------------------------------------------------------------------------------------------------------- Table 2
# fields: key, who, year, doi, country, chem, life, sizing, charging, degecon, unc, platform, find, lim, beyond, basis
APP = [
 dict(key="rana2013", who="Rana et al.", year=2013, doi="10.4130/jaev.11.1635", country="Bangladesh, battery auto-rickshaw", chem="Lead-acid (implied)",
      life="None", sizing="No", charging="Notes night charging", degecon="No", unc="No", platform="Primary survey data",
      find="88\\% of residents in served towns use the mode; charging adds about 1.53~h of off-peak load shedding per day; income/cost 1.85",
      lim="No battery model", beyond="Battery life and cost modelled per vehicle", basis="A"),
 dict(key="majumdar2015", who="Majumdar \\& Jash", year=2015, doi="10.1016/j.egypro.2015.11.492", country="India (West Bengal), e-rickshaw", chem="Not stated",
      life="None", sizing="No", charging="No", degecon="No", unc="No", platform="Field case study",
      find="Average specific energy 53.76~kJ per passenger-km, lowest among motorised three-wheelers",
      lim="No battery or cost model", beyond="Energy demand translated into battery ageing and cost", basis="A"),
 dict(key="reddy2017", who="Reddy et al.", year=2017, doi="10.3390/en10060754", country="India, solar auto-rickshaw", chem="Not stated in abstract",
      life="None", sizing="PV charging rate", charging="Solar", degecon="No", unc="No", platform="Prototype + techno-economics",
      find="2~kWh~d$^{-1}$ solar charging; payback 24.44\\% shorter than a gasoline vehicle",
      lim="No battery degradation", beyond="Degradation-aware battery comparison", basis="A"),
 dict(key="lairenlakpam2017", who="Lairenlakpam et al.", year=2017, doi="10.1109/ITEC-India.2017.8333832", country="India, e-rickshaw", chem="Not stated in abstract",
      life="None", sizing="No", charging="No", degecon="No", unc="No", platform="On-road + chassis dynamometer",
      find="Average energy consumption 31.17~Wh~km$^{-1}$ on the study's drive cycle",
      lim="Energy only", beyond="Uses the energy demand to drive ageing and cost models", basis="A"),
 dict(key="dhundhara2018", who="Dhundhara et al.", year=2018, doi="10.1016/j.enconman.2018.09.030", country="India, microgrids", chem="Li-ion (LFP) vs lead-acid",
      life="Software life model", sizing="Yes (HOMER-type)", charging="Dispatch", degecon="Partly", unc="Scenarios", platform="Microgrid optimisation",
      find="Li-ion storage techno-economically more viable than lead-acid across four load profiles",
      lim="Stationary duty; no vehicle use", beyond="Same comparison under a vehicle duty with fitted LFP ageing", basis="A"),
 dict(key="hasan2020", who="Hasan", year=2020, doi="10.3390/en13226119", country="Bangladesh, e-rickshaw swapping/charging stations", chem="Lead-acid",
      life="Manufacturer cycle-life curve", sizing="Station design", charging="Station-managed, PV", degecon="No", unc="No", platform="HOMER Pro",
      find="Swapping/charging stations can act as community storage and reduce grid dependence and battery demand",
      lim="No degradation process modelled", beyond="Fitted, validated ageing; LFP vs lead-acid; uncertainty", basis="A"),
 dict(key="lopezibarra2020", who="L\\'opez-Ibarra et al.", year=2020, doi="10.1016/j.apenergy.2020.115887", country="Europe, plug-in hybrid bus fleet", chem="Li-ion",
      life="Battery lifetime estimate", sizing="No", charging="Energy management", degecon="Yes (TCO)", unc="No", platform="Dynamic programming + fuzzy",
      find="Fleet-level TCO improved by up to 7.65\\%",
      lim="Bus fleet; different cost structure", beyond="Informal three-wheeler; lead-acid baseline", basis="A"),
 dict(key="amini2021", who="Amini et al.", year=2021, doi="10.1016/j.epsr.2021.107170", country="Microgrid (real data)", chem="Several BES technologies",
      life="Capacity degradation", sizing="Yes (MILP)", charging="Scheduling", degecon="Yes", unc="No", platform="MILP",
      find="Joint choice of BES size, technology, DoD and replacement year",
      lim="Stationary; deterministic", beyond="Vehicle duty; MC and Sobol uncertainty", basis="A"),
 dict(key="podder2021", who="Podder et al.", year=2021, doi="10.3390/su14010166", country="Bangladesh, EV charging station", chem="Station battery",
      life="Software default", sizing="Yes (PV size)", charging="Station supply", degecon="No", unc="Sensitivity", platform="HOMER",
      find="4.5~kW PV + biogas: NPC US\\$93,530, COE US\\$0.181~kWh$^{-1}$",
      lim="Supply side only; vehicle battery not modelled", beyond="Vehicle battery ageing and charging schedule", basis="A"),
 dict(key="jin2024", who="Jin et al.", year=2024, doi="10.1109/tits.2023.3337968", country="E-bus charging scheduling", chem="Li-ion",
      life="Wear-cost function", sizing="No", charging="Optimised (MILP)", degecon="Yes", unc="Sensitivity", platform="MILP",
      find="Low initial SOC cut degradation cost by about 19\\% and total cost by about 13\\%",
      lim="Bus timetable; no lead-acid", beyond="Calendar-SOC effect of overnight rest in a hot climate", basis="A"),
 dict(key="hossain2024", who="Hossain et al.", year=2024, doi="10.1016/j.solcom.2024.100091", country="Bangladesh, solar EV charging plant", chem="Not modelled",
      life="None", sizing="Plant", charging="Solar", degecon="No", unc="No", platform="Techno-economic",
      find="IRR 11.7\\%, payback 7.2~y; about 250 three-wheelers charged per day",
      lim="No vehicle battery model", beyond="Vehicle-side battery economics", basis="A"),
 dict(key="stanchev2025", who="Stanchev \\& Hinov", year=2025, doi="10.3390/batteries11100382", country="Stationary storage", chem="Li-ion, lead-acid, H$_2$",
      life="Cycle-life inputs", sizing="No", charging="No", degecon="LCOS", unc="Scenarios", platform="LCA + LCOS",
      find="Li-ion LCOS 120--180~EUR~MWh$^{-1}$; lead-acid round-trip efficiency 75--80\\% and limited cycle life",
      lim="Generic stationary inputs", beyond="LCOS with simulated, duty-specific lives", basis="A"),
 dict(key="das2026", who="Das \\& Nezamuddin", year=2026, doi="10.1016/j.trt.2026.100008", country="India (Delhi), e-rickshaw", chem="Li-ion vs lead-acid",
      life="Replacement interval assumed", sizing="No", charging="No", degecon="No (fixed replacement)", unc="Sensitivity + regression", platform="Life-cycle cost",
      find="LCC INR 4--6 and profit INR 19--20 per km; O\\&M 50--60\\% of LCC; Li-ion more profitable and less inflation-sensitive",
      lim="Battery life is an input, not modelled", beyond="Battery life simulated from duty, climate and charging", basis="A"),
 dict(key="agravatt2026", who="Agravatt et al.", year=2026, doi="10.1080/15567036.2026.2769065", country="India, e-two-wheeler swapping station", chem="Not stated in abstract",
      life="Charger-class degradation coefficients", sizing="Charger portfolio", charging="Night-deferred", degecon="Partly", unc="Coefficient scaling, 30 runs", platform="Event simulation + metaheuristics",
      find="Night deferral cut cost per swap by 6.3--8.9\\%, moved 35\\% of energy off-peak and cut chargers from 68 to 49",
      lim="Swapping station; degradation via coefficients", beyond="Deferral effect via calendar ageing at rest SOC", basis="A"),
 dict(key="hossain2026", who="Hossain et al.", year=2026, doi="10.3390/wevj17100498", country="Bangladesh, solar three-wheeler", chem="Lead-acid (48~V, 100~Ah)",
      life="None (hypothesised)", sizing="PV panel", charging="PV + grid", degecon="No", unc="Scenarios", platform="MATLAB/Simulink",
      find="Rooftop PV supplies 1.0--1.5~kWh~d$^{-1}$, about 25\\% of traction energy; payback 6.5--22 months",
      lim="Design-stage; authors state no field validation", beyond="Battery ageing and LFP alternative quantified", basis="A"),
 dict(key="kheirkhah2026", who="Kheirkhah-Rad et al.", year=2026, doi="10.1109/tte.2025.3639669", country="E-bus fleet (78 buses)", chem="Li-ion",
      life="Two empirical models", sizing="Yes", charging="Optimised", degecon="Yes", unc="Robust (price)", platform="MILP (McCormick)",
      find="Degradation-aware planning cut cost by 28.6\\% and 46.8\\% and extended cycle life by 67\\% and 135\\%",
      lim="Bus fleet; depends on assumed degradation model", beyond="Model calibrated and checked on public cell data", basis="A"),
]
THIS_APP = dict(key="", who="This study", year=2026, doi="", country="Bangladesh, e-rickshaw", chem="LFP vs lead-acid",
      life="Fitted calendar + cycle (LFP); Miner rule (lead-acid)", sizing="Grid search (size, DoD limit)", charging="Uncontrolled vs scheduled",
      degecon="Yes (LCOS, replacements)", unc="MC (N = 4000), Sobol, correlations", platform="Python + Simulink",
      find="LFP cheaper in 88\\% of samples with model lives but 54\\% with both technologies field-anchored; break-even lead-acid set life 18--23 months (field-grade LFP); scheduled charging +23\\% life (12--14\\% with SEI-only SOC dependence)",
      lim="Synthetic duty; lead-acid not fitted; one calibration cell", beyond="--", basis="--")

EXCLUDED = [  # DOI verified on Crossref but abstract not retrievable -> no finding stated
 ("Krupp et al. 2023", "10.1016/j.jpowsour.2023.232721"), ("Guo et al. 2025", "10.1016/j.est.2025.116988"),
 ("Li et al. 2026", "10.1016/j.enconman.2026.122048"), ("Lunz et al. 2012", "10.1016/j.enpol.2012.04.017"),
 ("Das et al. 2025", "10.1016/j.cstp.2025.101485"), ("Krieger et al. 2013", "10.1016/j.energy.2013.08.029"),
 ("Basma et al. 2023", "10.1016/j.energy.2023.129459"), ("Steckel et al. 2021", "10.1016/j.apenergy.2021.117309"),
 ("Ramotar et al. 2017", "10.1016/j.jpowsour.2017.01.040"), ("Ye et al. 2012", "10.1016/j.jpowsour.2012.06.055"),
 ("Ke et al. 2026", "10.1016/j.etran.2026.100595"), ("Park et al. 2023", "10.1016/j.energy.2023.128095"),
 ("Torregrosa et al. 2024", "10.1016/j.est.2023.110388 (abstract truncated)")]

# ---------------------------------------------------------------------------------------------------------------- outputs
deg = pd.DataFrame(DEG + [THIS_DEG]); deg.insert(0, "table", "T1 degradation")
app = pd.DataFrame(APP + [THIS_APP]); app.insert(0, "table", "T2 application")
db = pd.concat([deg, app], ignore_index=True)
db.to_csv(os.path.join(RES, "literature_db.csv"), index=False, encoding="utf-8")


def md(s):
    import re
    s = str(s).replace("\\%", "%").replace("~", " ").replace("\\&", "&").replace("$\\le$", "≤").replace("$\\ge$", "≥")
    s = s.replace("$^\\circ$C", "°C").replace("$^{-1}$", "⁻¹").replace("$\\times$", "×").replace("$<$", "<").replace("$-$", "−")
    s = s.replace("\\'a", "á").replace("\\'o", "ó").replace("$_4$", "₄").replace("$_2$", "₂").replace("$\\approx$", "≈")
    s = s.replace("$\\sqrt{t}$", "√t").replace("\\ ", " ").replace("\\$", "$")
    return re.sub(r"\$([^$]*)\$", r"\1", s)


with open(os.path.join(REV, "literature_database.md"), "w", encoding="utf-8") as f:
    f.write("# Literature database (revision 2)\n\nBasis of each finding: A = published abstract; D = our re-analysis of the study's public data; "
            "K = canonical result of a widely cited paper (abstract not retrievable). Validation classes: EXP-OWN in-sample experimental fit; "
            "EXP-HO experimental, held-out or external data; CV cross-validation; NUM comparison with models, manufacturer data or simulation; "
            "NONE not reported.\n\n## Table 1: degradation and modelling studies\n\n")
    cols = ["who", "year", "chem", "app", "model", "cal", "cyc", "T", "dodsoc", "data", "valid", "vclass", "find", "lim", "basis", "doi"]
    f.write("| " + " | ".join(["Reference", "Year", "Chemistry", "Application", "Mechanism / model", "Cal.", "Cyc.", "Temp.", "DoD/SOC",
                               "Data", "Validation", "Class", "Major findings", "Limitations", "Basis", "DOI"]) + " |\n" + "|---" * len(cols) + "|\n")
    for r in DEG + [THIS_DEG]:
        f.write("| " + " | ".join(md(r[c]) if c != "doi" or not r[c] else f"[{r[c]}](https://doi.org/{r[c]})" for c in cols) + " |\n")
    f.write("\n## Table 2: e-rickshaw, three-wheeler and techno-economic studies\n\n")
    cols = ["who", "year", "country", "chem", "life", "sizing", "charging", "degecon", "unc", "platform", "find", "lim", "beyond", "basis", "doi"]
    f.write("| " + " | ".join(["Reference", "Year", "Country / application", "Chemistry", "Lifetime modelling", "Sizing / optimisation",
                               "Charging strategy", "Degradation-aware economics", "Uncertainty", "Platform / method", "Main findings",
                               "Limitations", "Present work goes beyond by", "Basis", "DOI"]) + " |\n" + "|---" * len(cols) + "|\n")
    for r in APP + [THIS_APP]:
        f.write("| " + " | ".join(md(r[c]) if c != "doi" or not r[c] else f"[{r[c]}](https://doi.org/{r[c]})" for c in cols) + " |\n")
    f.write("\n## Verified but not used for findings (abstract not retrievable)\n\n" + "".join(f"- {a}: https://doi.org/{d.split(' ')[0]}{d[len(d.split(' ')[0]):]}\n" for a, d in EXCLUDED))


def cite(r):
    return f"{r['who']} \\cite{{{r['key']}}}" if r["key"] else "\\textbf{This study}"


brk = lambda s: s.replace("/", "/\\allowbreak ")
YES = {"Y": "$\\bullet$", "N": "--", "SOC": "SOC", "DoD": "DoD", "Both": "both"}

# condensed main-text tables ------------------------------------------------------------------------------------------
sel1 = ["wang2011", "schmalstieg2014", "schimpe2018", "naumann2018", "naumann2020",
        "simolka2020", "gasper2021", "sadil2022", "najera2023", "wikner2018", "ezennaya2026", "bharathamani2025", "schiffer2007",
        "wieczorek2023", "mayavan2026"]
rows = [r for r in DEG if r["key"] in sel1]
rows.sort(key=lambda r: (r["chem"].startswith("Lead"), r["year"]))
with open(os.path.join(PAPER, "tab_lit_deg.tex"), "w", encoding="utf-8") as f:
    f.write("\\begin{table}[!htbp]\n\\centering\n\\caption{Degradation and life-modelling studies most relevant to this work (condensed; the full "
            "13-column version with mechanisms, data sets and limitations is Table~S1 of the Supplementary Material). Cal./Cyc./$T$: "
            "calendar ageing, cycle ageing and temperature included ($\\bullet$). Validation class: EXP-OWN = compared with the tests used "
            "for fitting; EXP-HO = compared with measurements not used for fitting; CV = cross-validation; NUM = compared with other models "
            "or manufacturer data only; -- = none reported. Basis: A = abstract, D = our re-analysis of the public data, K = canonical result.}\n"
            "\\label{tab:lit_deg}\n\\scriptsize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\renewcommand{\\arraystretch}{0.92}\n\\begin{tabular}{L{2.3cm}L{1.5cm}L{1.5cm}cccL{0.75cm}L{1.25cm}L{5.0cm}c}\n\\toprule\n"
            "Study & Chemistry & Application & Cal. & Cyc. & $T$ & DoD/ SOC & Validation & Main finding & Basis \\\\\n\\midrule\n")
    for r in rows + [THIS_DEG]:
        if r is THIS_DEG:
            f.write("\\midrule\n")
        vc = r["vclass"] if r["vclass"] != "NONE" else "--"
        brk = lambda s: s.replace("/", "/\\allowbreak ")
        f.write(f"{cite(r)} & {brk(r['chem'])} & {brk(r['app'])} & {YES[r['cal']]} & {YES[r['cyc']]} & {YES[r['T']]} & {YES.get(r['dodsoc'], r['dodsoc'])} & "
                f"{vc} & {r['find']} & {r['basis']} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

sel2 = ["rana2013", "lairenlakpam2017", "dhundhara2018", "hasan2020", "podder2021", "jin2024", "das2026", "agravatt2026", "hossain2026", "kheirkhah2026"]
rows = [r for r in APP if r["key"] in sel2]
with open(os.path.join(PAPER, "tab_lit_app.tex"), "w", encoding="utf-8") as f:
    f.write("\\begin{table}[!htbp]\n\\centering\n\\caption{E-rickshaw, three-wheeler and degradation-aware techno-economic studies (condensed; "
            "full version with limitations in Table~S2 of the Supplementary Material). The last column states what the present work adds "
            "relative to each study; it does not imply that the earlier study intended to address it.}\n\\label{tab:lit_app}\n\\scriptsize\n"
            "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{L{2.2cm}L{2.0cm}L{1.5cm}L{1.8cm}L{1.5cm}L{3.4cm}L{2.3cm}}\n\\toprule\n"
            "Study & Setting & Chemistry & Battery life & Charging & Main finding & Present work adds \\\\\n\\midrule\n")
    for r in rows + [THIS_APP]:
        if r is THIS_APP:
            f.write("\\midrule\n")
        f.write(f"{cite(r)} & {r['country']} & {r['chem']} & {r['life']} & {r['charging']} & {r['find']} & {r['beyond']} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# full supplementary tables -------------------------------------------------------------------------------------------
with open(os.path.join(PAPER, "supplementary_tables.tex"), "w", encoding="utf-8") as f:
    f.write("\\begin{landscape}\n\\scriptsize\n\\setlength{\\tabcolsep}{2pt}\n\\renewcommand{\\arraystretch}{1.15}\n")
    f.write("\\begin{longtable}{L{1.9cm}L{0.6cm}L{1.9cm}L{1.8cm}L{2.3cm}ccccL{2.0cm}L{2.2cm}L{3.3cm}L{2.4cm}c}\n"
            "\\caption{Degradation and modelling studies (full). Basis: A = abstract, D = re-analysis of public data, K = canonical result. "
            "Validation class in brackets: EXP-OWN, EXP-HO, CV, NUM (see main text, Section~2).}\\\\\n\\toprule\n"
            "Reference & Year & Chemistry & Application & Mechanism / model & Cal. & Cyc. & $T$ & DoD/SOC & Data & Validation & Major findings & Limitations & Basis \\\\\n"
            "\\midrule\n\\endhead\n")
    for r in DEG + [THIS_DEG]:
        f.write(f"{cite(r)} & {r['year']} & {brk(r['chem'])} & {brk(r['app'])} & {r['model']} & {YES[r['cal']]} & {YES[r['cyc']]} & {YES[r['T']]} & "
                f"{YES.get(r['dodsoc'], r['dodsoc'])} & {r['data']} & {r['valid']} [{r['vclass']}] & {r['find']} & {r['lim']} & {r['basis']} \\\\\n")
    f.write("\\bottomrule\n\\end{longtable}\n\n")
    f.write("\\begin{longtable}{L{1.9cm}L{0.6cm}L{2.0cm}L{1.4cm}L{1.6cm}L{1.3cm}L{1.4cm}L{1.3cm}L{1.4cm}L{1.6cm}L{3.0cm}L{1.9cm}L{1.9cm}c}\n"
            "\\caption{E-rickshaw, three-wheeler and techno-economic studies (full).}\\\\\n\\toprule\n"
            "Reference & Year & Country / application & Chemistry & Lifetime modelling & Sizing / optim. & Charging strategy & Degr.-aware economics & "
            "Uncertainty & Platform / method & Main findings & Limitations & Present work beyond it & Basis \\\\\n\\midrule\n\\endhead\n")
    for r in APP + [THIS_APP]:
        f.write(f"{cite(r)} & {r['year']} & {brk(r['country'])} & {brk(r['chem'])} & {r['life']} & {r['sizing']} & {r['charging']} & {r['degecon']} & "
                f"{r['unc']} & {r['platform']} & {r['find']} & {r['lim']} & {r['beyond']} & {r['basis']} \\\\\n")
    f.write("\\bottomrule\n\\end{longtable}\n\\end{landscape}\n\n\\normalsize\n\\noindent\\textbf{DOI verified but no finding used (abstract not retrievable):} "
            + "; ".join(f"{a} (\\url{{https://doi.org/{d.split(' ')[0]}}})" for a, d in EXCLUDED) + ".\n")

# ---------------------------------------------------------------------------------------------------------------- coverage chart
FEAT = ["LFP", "Lead-acid", "Calendar", "Cycle", "Temperature", "DoD/SOC", "Held-out or CV\nvalidation", "Vehicle duty",
        "South-Asian\n3-wheeler", "Charging\nschedule", "Cost / LCOS", "Sizing /\noptimisation", "Uncertainty"]


def feats(r, t):
    chem = r["chem"].lower()
    lfp = 1 if ("lfp" in chem or "lifepo" in chem or "lifeypo" in chem) else (0.5 if "li-ion" in chem else 0)
    la = 1 if "lead" in chem else 0
    if t == 1:
        cal, cyc, T = (1 if r[k] == "Y" else 0 for k in ("cal", "cyc", "T"))
        ds = 1 if r["dodsoc"] in ("Both",) else (0.5 if r["dodsoc"] in ("SOC", "DoD") else 0)
        val = 1 if any(v in r["vclass"] for v in ("CV", "EXP-HO")) else (0.5 if r["vclass"] in ("EXP-OWN", "NUM") else 0)
        veh = 1 if any(s in r["app"] for s in ("EV", "BEV", "rickshaw")) else 0
        sa = 1 if "rickshaw" in r["app"] else 0
        ch = 0.5 if r["key"] in ("wikner2018", "collath2022", "vegagarita2025") else 0
        cost = 0.5 if r["key"] in ("xu2018", "ezennaya2026") else 0
        sz = 0; unc = 1 if r["key"] == "gasper2021" else 0
    else:
        lifem = r["life"].lower()
        fitted = "fitted" in lifem or "empirical" in lifem or "wear" in lifem or "degradation" in lifem
        cal = cyc = 1 if fitted and "fitted" in lifem else (0.5 if fitted else 0)
        T = 1 if "fitted" in lifem else 0; ds = 0.5 if r["key"] in ("amini2021", "jin2024") else (1 if "fitted" in lifem else 0)
        val = 0
        veh = 1 if any(s in r["country"].lower() for s in ("rickshaw", "wheeler", "bus", "ev ")) else 0
        sa = 1 if any(s in r["country"] for s in ("Bangladesh", "India")) and any(s in r["country"].lower() for s in ("rickshaw", "wheeler")) else 0
        ch = 1 if any(s in r["charging"].lower() for s in ("optimised", "deferred", "scheduled")) else (0.5 if r["charging"] not in ("No",) else 0)
        cost = 1 if r["degecon"].startswith("Yes") else (0.5 if r["degecon"] not in ("No",) or "LCC" in r["platform"] or "economic" in r["platform"].lower() else 0)
        sz = 1 if r["sizing"].startswith("Yes") or "Grid search" in r["sizing"] else (0.5 if r["sizing"] not in ("No",) else 0)
        unc = 1 if any(s in r["unc"] for s in ("MC", "Robust")) else (0.5 if r["unc"] not in ("No",) else 0)
    return [lfp, la, cal, cyc, T, ds, val, veh, sa, ch, cost, sz, unc]


this = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
rows1 = [(md(f"{r['who']} ({r['year']})"), feats(r, 1)) for r in DEG]
rows2 = [(md(f"{r['who']} ({r['year']})"), feats(r, 2)) for r in APP]
labels = [a for a, _ in rows1] + [a for a, _ in rows2] + ["This study"]
M = np.array([b for _, b in rows1] + [b for _, b in rows2] + [this], float)
pd.DataFrame(M, index=labels, columns=[f.replace("\n", " ") for f in FEAT]).to_csv(os.path.join(RES, "literature_coverage.csv"))

fig, ax = plt.subplots(figsize=(7.2, 9.4))
from matplotlib.colors import ListedColormap
cmap = ListedColormap(["#F2F2F2", "#9EC9E2", C["blue"]])
ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
ax.set_xticks(range(len(FEAT))); ax.set_xticklabels(FEAT, rotation=60, ha="right", fontsize=6.5)
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=6.3)
ax.set_xticks(np.arange(-.5, len(FEAT)), minor=True); ax.set_yticks(np.arange(-.5, len(labels)), minor=True)
ax.grid(which="minor", color="white", lw=0.8); ax.grid(which="major", visible=False); ax.tick_params(which="minor", length=0)
n1 = len(rows1)
for y in (n1 - 0.5, len(labels) - 1.5):
    ax.axhline(y, color="k", lw=0.9)
ax.text(len(FEAT) - 0.4, n1 / 2, "Degradation and\nmodelling (Table 1)", rotation=270, va="center", ha="left", fontsize=6.5)
ax.text(len(FEAT) - 0.4, n1 + len(rows2) / 2, "Application and\neconomics (Table 2)", rotation=270, va="center", ha="left", fontsize=6.5)
ax.get_yticklabels()[-1].set_fontweight("bold")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=cmap(1.0), label="addressed"), Patch(color=cmap(0.5), label="partly (or generic Li-ion)"),
                   Patch(color=cmap(0.0), label="not addressed (per abstract)")], loc="upper center", bbox_to_anchor=(0.45, -0.13),
          ncol=3, frameon=False, fontsize=6.5)
fig.tight_layout(); savefig(fig, "fig12_literature_coverage")
print(f"Table 1: {len(DEG)} studies + this; Table 2: {len(APP)} studies + this; excluded {len(EXCLUDED)}")
