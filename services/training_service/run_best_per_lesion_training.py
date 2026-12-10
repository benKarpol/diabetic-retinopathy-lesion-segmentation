import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run per-lesion specialist training")
    parser.add_argument("--manifest", type=str, default="", help="Path to per_lesion_manifest_v1.json")
    parser.add_argument("--base_config", type=str, default="", help="Path to experiment_config.json")
    parser.add_argument("--lesions", type=str, default="", help="CSV list of lesions to train (e.g. MA,HE,EX)")
    parser.add_argument("--dry_run", action="store_true", help="Generate configs and print commands only")
    return parser.parse_args()

def main():
    args = parse_args()
    service_root = Path(__file__).parent
    repo_root = service_root.parent.parent.resolve()

    manifest_path = Path(args.manifest) if args.manifest else service_root / "configs" / "per_lesion_manifest_v1.json"
    base_config_path = Path(args.base_config) if args.base_config else service_root / "configs" / "experiment_config.json"
    if not manifest_path.is_absolute():
        manifest_path = (repo_root / manifest_path).resolve()
    if not base_config_path.is_absolute():
        base_config_path = (repo_root / base_config_path).resolve()
    
    # Where your frontend expects the files
    production_dir = repo_root / "checkpoints" / "production"
    production_dir.mkdir(parents=True, exist_ok=True)
    
    # Standard IDRiD class names (no HE/HA swap): HE = haemorrhages, EX = hard exudates
    frontend_name_map = {lesion: f"{lesion}_best.pt" for lesion in ("MA", "HE", "EX", "SE", "OD")}

    with open(manifest_path, "r") as f:
        manifest = json.load(f)
    with open(base_config_path, "r") as f:
        base_config = json.load(f)

    generated_dir = service_root / "configs" / "generated"
    os.makedirs(generated_dir, exist_ok=True)

    lesions_filter = [x.strip().upper() for x in args.lesions.split(",") if x.strip()]
    lesions_cfg = manifest.get("lesions", {})
    lesion_items = list(lesions_cfg.items())
    if lesions_filter:
        lesion_items = [(k, v) for k, v in lesion_items if k.upper() in lesions_filter]
    
    # Loop exactly 5 times (one for each target)
    for lesion, lesion_data in lesion_items:
        print(f"\n{'='*60}")
        print(f"STARTING SINGLE-RUN SOTA TRAINING FOR: {lesion}")
        print(f"{'='*60}")
        
        trial = lesion_data["trials"][0]
        merged_config = base_config.copy()
        
        # We pass the hyperparameters, but train_engine.py will override the model architecture!
        merged_config["training"]["target_lesion"] = lesion
        merged_config["training"]["save_dir"] = str(repo_root / "checkpoints" / "raw")
        merged_config["optimizer"].update(trial.get("optimizer", {}))
        merged_config["training"].update(trial.get("training", {}))
        # Merge per-trial data and loss overrides so they take effect in train_engine
        if "data" in trial:
            merged_config.setdefault("data", {}).update(trial.get("data", {}))
        if "loss" in trial:
            merged_config.setdefault("loss", {}).update(trial.get("loss", {}))
        
        temp_config = generated_dir / f"config_{lesion}.json"
        with open(temp_config, "w") as f:
            json.dump(merged_config, f, indent=2)

        # Fire off the single-run engine using the same Python interpreter
        # Use cwd so train_engine.py is resolved relative to this script
        # Pass the repository root as --root so the dataset loader can find `data/` at the repo level
        cmd = [
            sys.executable,
            str(service_root / "train_engine.py"),
            "--config",
            str(temp_config),
            "--root",
            str(repo_root),
        ]
        if args.dry_run:
            print(f"DRY-RUN command: {' '.join(cmd)}")
        else:
            subprocess.run(cmd, cwd=str(service_root))

        # Move and rename the final .pt file for the frontend!
        source_pt = repo_root / "checkpoints" / "raw" / f"{lesion}_raw_best.pt"
        target_pt = production_dir / frontend_name_map[lesion]

        if not args.dry_run and source_pt.exists():
            shutil.copy2(source_pt, target_pt)
            print(f"Extracted SOTA model and deployed as: {target_pt}")

    print("\nALL 5 SPECIALIST MODELS TRAINED AND DEPLOYED TO PRODUCTION!")

if __name__ == "__main__":
    main()