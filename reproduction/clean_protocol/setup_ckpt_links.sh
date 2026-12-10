#!/bin/bash
# Local link folders used by the evaluation scripts (standard names: EX = hard exudates, HE = haemorrhages), pointing at the seed-42 training outputs in ckpt/.
# ckpt/ is created by train_clean.py (git-ignored); the released copies of the same weights are checkpoints/standard/*.pt (Git LFS).
cd "$(dirname "$0")"
rm -rf ckpt_best && mkdir ckpt_best
for L in OD EX SE HE MA; do ln -s ../ckpt/${L}_clean_s42.pt ckpt_best/${L}_best.pt; done
rm -rf ckpt_best_s7   # re-created by seed7_eval.py
ls -l ckpt_best
