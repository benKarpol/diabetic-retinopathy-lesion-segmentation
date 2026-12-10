"""Import FIRST in any downstream script run against the clean models: redirects checkpoints/outputs and applies the validation-chosen direct input size per lesion."""
import json
from pathlib import Path
import clean_common as K
C = K.C; CP = K.CP
C.OUTPUT_ROOT = CP / "results_clean"; C.CHECKPOINT_ROOT = CP / "ckpt_best"
import infer as I
import functools, infer as _I; _I._run = functools.partial(_I._run, bs=1)  # tile batch 1: lower peak memory on this machine, identical outputs (eval mode)
THR = json.load(open(CP / "thresholds_clean.json"))["direct"]
_lesion = {}; _orig_load = C.load_specialist
def _load(L, dev): m = _orig_load(L, dev); _lesion[id(m.model)] = L; return m
C.load_specialist = _load
_orig_fp = I.full_probs
def _fp(model, rgb, dev, modes, *a, **k): return _orig_fp(model, rgb, dev, [("direct", THR[_lesion[id(model.model)]]["inference_size"])], *a, **k)
I.full_probs = _fp
