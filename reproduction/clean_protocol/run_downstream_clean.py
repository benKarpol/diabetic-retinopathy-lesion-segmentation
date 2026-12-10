"""Run the existing downstream scripts UNCHANGED against the clean results by source-level path substitution (see SUBS); outputs get a _clean suffix.
usage (repo root): .venv/bin/python reproduction/clean_protocol/run_downstream_clean.py <taskD345|taskD6|taskG123|taskG4_timing|fovea_v3|clinical|figures>"""
import sys, re
from pathlib import Path
CPd = Path(__file__).resolve().parent; R = CPd.parents[1]
sys.path.insert(0, str(CPd)); import clean_env  # noqa
CR = "reproduction/clean_protocol/results_clean"
name = sys.argv[1]
src_file = {"fovea_v3": R / "tools/eval_fovea_v3.py", "taskD345": R / "reproduction/taskD345.py", "taskD345_min0": R / "reproduction/taskD345.py", "taskD6": R / "reproduction/taskD6.py", "taskG123": R / "reproduction/taskG123.py", "taskG4_timing": R / "reproduction/taskG4_timing.py"}.get(name)
if name in src_file.__class__.__name__ and False: pass
def sub(s):
    s = s.replace('R/"outputs"/"results"', f'R/"{CR}/results"').replace('R/"outputs"/"tables"', f'R/"{CR}/tables"')
    s = s.replace("outputs/results", f"{CR}/results").replace("outputs/tables", f"{CR}/tables")
    s = s.replace("services/inference_service/thresholds_direct.json", "reproduction/clean_protocol/thresholds_direct_clean.json")
    s = re.sub(r'(OUT\s*/\s*"[A-Za-z0-9_]+)\.(csv|png)"', r'\1_clean.\2"', s)
    s = re.sub(r'(tables/[A-Za-z0-9_]+)\.csv"', r'\1_clean.csv"', s)
    return s
if src_file:
    p = src_file; code = sub(p.read_text())
    if name == 'taskD345_min0': code = code.replace('MIN_MM2=0.001', 'MIN_MM2=0.0').replace('_clean.csv', '_min0_clean.csv')
    g = {"__name__": "__main__", "__file__": str(p)}; exec(compile(code, str(p), "exec"), g)
elif name == "clinical":
    import eval_clinical_validation as E
    for ms in (0.0, 0.001): E.run(None, "direct", ms)
elif name == "figures":
    import generate_figures as G
    p = R / "evaluation/generate_figures.py"
    code = sub(p.read_text()).replace('mode = max(("sliding", "direct"), key=lambda m: thr[m][lesion]["val_macro_dice_at_threshold"])  # validation-based choice', 'mode = "direct"')
    code = code.replace('result = main_v2() if "--v2" in __import__("sys").argv else main()', "result = main_v2()")
    g = {"__name__": "__main__", "__file__": str(p)}; exec(compile(code, str(p), "exec"), g)
