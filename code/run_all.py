"""Regenerate every result (results/*.json) and figure (paper/figs) from the raw data, in order.

Usage:  python run_all.py
Raw data must be in data/raw (see README for download links and SHA-256 hashes).
Two optional steps use other tools and are skipped, with the stored results kept, if the tool is missing:
  - the Simulink cross-check (matlab/s04b_simulink_pack.m) needs MATLAB with Simulink, found on PATH or through
    the MATLAB environment variable (path to matlab.exe);
  - the physics-based SEI check (s03b_pybamm_sei.py) needs PyBaMM (pip install pybamm).
"""
import subprocess, sys, time, os, shutil, importlib.util

here = os.path.dirname(os.path.abspath(__file__))
MATLAB = os.environ.get("MATLAB") or shutil.which("matlab")
HAS_PYBAMM = importlib.util.find_spec("pybamm") is not None

STEPS = ["s00_flow_diagram.py", "s01_audit_gmp.py", "s02_fit_fade.py", "s02d_benchmark_sqrt.py", "s02b_external_sadil.py", "s02c_external_bath280.py", "s02e_external_bharathamani.py", "s02f_external_vilsen.py",
         "s03_ecm.py", "check_r0.py", "PYBAMM:s03b_pybamm_sei.py",
         "s04_duty_cycle.py", "MATLAB:s04b_simulink_pack", "s04c_simulink_figure.py",
         "s05_scenarios_opt.py", "s04d_measured_cycle.py", "check_soc_shape.py", "s06_uncertainty.py", "check_mc_corner.py",
         "s06b_correlation.py", "s05c_leadacid_mit.py", "s06c_leadacid_evidence.py", "s10_robustness.py", "s11_breakeven_life_sobol.py", "s12_review5.py", "s13_model_comparison.py", "s14_review6.py", "s15_review7.py", "s16_field_reports.py", "s17_review8.py", "s18_duty_scenarios.py", "s19_ml_calendar.py", "s20_quality_hust_socband.py", "s20b_socband_table.py", "s21_duty_ml.py", "s22_domain_contour.py", "s23_kassem_soc.py", "s08_breakeven_charging.py", "s09_literature.py", "s07_summary.py", "audit_numbers.py"]
for s in STEPS:
    t = time.time()
    print(f"=== {s}", flush=True)
    if s.startswith("MATLAB:"):
        if not MATLAB:
            print("MATLAB not found: Simulink step skipped (set MATLAB=path\\to\\matlab.exe to run it)")
            continue
        r = subprocess.run([MATLAB, "-batch", s.split(":", 1)[1]], cwd=os.path.join(here, "matlab"))
    elif s.startswith("PYBAMM:"):
        if not HAS_PYBAMM:
            print("PyBaMM not installed: SEI cross-check skipped, stored results/pybamm_sei.json used")
            continue
        r = subprocess.run([sys.executable, os.path.join(here, s.split(":", 1)[1])], cwd=here)
    else:
        r = subprocess.run([sys.executable, os.path.join(here, s)], cwd=here)
    if r.returncode != 0:
        sys.exit(f"step {s} failed")
    print(f"=== {s} done in {time.time() - t:.0f} s", flush=True)
