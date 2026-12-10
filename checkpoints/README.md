# Model weights

Five specialist models (`OD_best.pt`, `EX_best.pt`, `SE_best.pt`, `HE_best.pt`, `MA_best.pt`, about 85 MB each) are attached to the GitHub release of this repository, not stored in git.

```bash
python scripts/download_weights.py
```

The files are saved to `checkpoints/standard/` and verified against `SHA256SUMS`. Each checkpoint embeds the model configuration; thresholds and input sizes used by the app are in `services/inference_service/thresholds_direct.json`.
