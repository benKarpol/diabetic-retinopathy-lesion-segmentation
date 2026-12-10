"""FINAL one-shot test evaluation of the clean seed-42 models, using evaluation/eval_official_test.py UNCHANGED (monkeypatched: checkpoint dir,
output dir, thresholds file, per-lesion direct input size chosen on validation in thresholds_clean.json). Refuses to run if thresholds_clean.json is absent
or if a test marker already exists (test used exactly once per final model). Writes results_clean/results/*."""
import sys, json, time, shutil, os
from pathlib import Path
import clean_common as K
C = K.C; CP = K.CP
tf = CP / "thresholds_clean.json"; assert tf.exists(), "thresholds_clean.json must exist before any test access"
marker = CP / "logs" / "TEST_ACCESS_s42.json"; assert not marker.exists(), "test already evaluated once for these models"
thr = json.load(open(tf)); frozen = tf.stat().st_mtime
OUT0 = CP / "results_clean"; (OUT0 / "results").mkdir(parents=True, exist_ok=True)
json.dump({"direct": {L: {"threshold": v["threshold"]} for L, v in thr["direct"].items()}}, open(OUT0 / "results" / "thresholds_v2.json", "w"), indent=1)
C.OUTPUT_ROOT = OUT0; C.CHECKPOINT_ROOT = CP / "ckpt_best"
import eval_official_test as E, infer as I
E.MODES = {"direct": [("direct", 512)]}
lesion_of = {}; _orig_load = C.load_specialist
def _load(L, dev): m = _orig_load(L, dev); lesion_of[id(m.model)] = L; return m
C.load_specialist = _load
_orig_fp = I.full_probs
def _fp(model, rgb, dev, modes, *a, **k): return _orig_fp(model, rgb, dev, [("direct", thr["direct"][lesion_of[id(model.model)]]["inference_size"])], *a, **k)
I.full_probs = _fp
marker.write_text(json.dumps(dict(first_test_access=time.strftime("%Y-%m-%dT%H:%M:%S"), thresholds_frozen_mtime=frozen, split_sha256=thr["meta"]["split_sha256"],
    checkpoints={k: os.path.realpath(CP / "ckpt_best" / k) for k in os.listdir(CP / "ckpt_best")})))
try: E.main()
except ValueError as e: print("known runtime-summary line failure after CSVs were written:", e)
print("DONE")
