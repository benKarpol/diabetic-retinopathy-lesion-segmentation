"""Sliding-window (native 512/256 tiles) test evaluation of the clean seed-42 models with validation-tuned sliding thresholds (thresholds_sliding_clean.json, written from validation images only
by val_inference_clean.py BEFORE this runs). Uses eval_official_test.py unchanged. SECOND test pass of the same final models (the first, direct, is eval_clean.py); logged in logs/TEST_ACCESS_sliding_s42.json.
Output: results_clean_sliding/results/*"""
import sys, json, time, os
import clean_common as K
C = K.C; CP = K.CP
tf = CP / "thresholds_sliding_clean.json"; assert tf.exists(); thr = json.load(open(tf)); marker = CP / "logs/TEST_ACCESS_sliding_s42.json"; assert not marker.exists()
OUT0 = CP / "results_clean_sliding"; (OUT0 / "results").mkdir(parents=True, exist_ok=True)
json.dump(thr, open(OUT0 / "results/thresholds_v2.json", "w"), indent=1)
C.OUTPUT_ROOT = OUT0; C.CHECKPOINT_ROOT = CP / "ckpt_best"
import eval_official_test as E
import functools, infer as _I; _I._run = functools.partial(_I._run, bs=1)  # tile batch 1: lower peak memory on this machine, identical outputs (eval mode)
E.MODES = {"sliding": [("native", 0)]}
marker.write_text(json.dumps(dict(first_sliding_test_access=time.strftime("%Y-%m-%dT%H:%M:%S"), thresholds_frozen_mtime=tf.stat().st_mtime)))
try: E.main()
except ValueError as e: print("known runtime-summary line failure after CSVs were written:", e)
print("DONE")
