"""05_run_table.csv from configs/ + logs/ (+ ablation). Hours = sum of per-epoch seconds (training time excluding resume gaps)."""
import json, glob, pandas as pd
from pathlib import Path
CP = Path(__file__).resolve().parent; rows = []
for base, tag in ((CP, "main"), (CP / "ablation", "ablation")):
    for cf in sorted(glob.glob(str(base / "configs/*.json"))):
        c = json.load(open(cf)); n = c["name"]
        if "sanity" in n: continue
        lf = base / "logs" / f"{n}.csv"
        if not lf.exists(): continue
        d = pd.read_csv(lf); b = d.loc[d.val_dice.idxmax()]; stdout = base / "logs" / f"stdout_{n}.txt"; txt = stdout.read_text() if stdout.exists() else ""
        cap_hit = "TIME CAP" in txt; es = "early stopping" in txt
        sched = c["scheduler"]; rows.append(dict(group=tag, run=n, lesion=c["lesion"], seed=c["seed"], variant=c.get("variant", "baseline-recipe"), epochs_run=int(d.epoch.max()), epoch_cap=c["epoch_cap"], best_epoch=int(b.epoch), best_val_dice_0_5_train_res=b.val_dice,
            hours=d.seconds.sum() / 3600, lr_encoder_decoder=f"{sched.get('eta_min')} eta_min; see encoder/decoder in README", batch_size=c["batch_size"], micro_batch=c["micro_batch"], img_size=c["img_size"],
            stopped_by=("wall-time cap" if cap_hit else "early stopping" if es else "epoch cap/other"), wall_time_cap_hit="yes" if cap_hit else "no", max_hours=c["max_hours"], optimizer="AdamW (betas .9/.999, eps 1e-8, wd %s; two groups enc/dec)" % c["weight_decay"],
            scheduler=sched["type"], n_train_usable=c["n_train_usable"], n_val_usable=c["n_val_usable"], split_sha256=c["split_sha256"], device=c["device"], torch=c["torch"], started=c["started"], git_commit=c["git"]))
import sys; R = CP.parents[1]; E = json.load(open(CP / "recipe/checkpoint_embedded_configs.json"))
for r in rows:
    t = E[r["lesion"]]["config"]["training"]; r["encoder_lr"] = t["encoder_lr"]; r["decoder_lr"] = t["decoder_lr"]; r["lr_encoder_decoder"] = f"{t['encoder_lr']} / {t['decoder_lr']}"
pd.DataFrame(rows).to_csv(CP / "run_table.csv", index=False); print(pd.DataFrame(rows).drop(columns=["split_sha256", "git_commit", "device", "started"]).round(3).to_string())
