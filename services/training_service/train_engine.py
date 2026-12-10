import argparse
import csv
from datetime import datetime
import json
import torch
from pathlib import Path
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from core.dataset import make_train_val_datasets, CLASS_TO_INDEX
from core.model import build_winning_model, get_winning_loss

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--root", type=str, default=".")
    return parser.parse_args()


def binary_dice_from_logits(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> float:
    """Mean Dice for a batch of binary masks from RAW LOGITS (single sigmoid, applied here)."""
    preds = (torch.sigmoid(logits) > 0.5).float()

    preds = preds.reshape(preds.shape[0], -1)
    target = target.reshape(target.shape[0], -1)

    intersection = (preds * target).sum(dim=1)
    denom = preds.sum(dim=1) + target.sum(dim=1)
    dice = (2.0 * intersection + eps) / (denom + eps)
    return float(dice.mean().item())

def main():
    args = parse_args()
    with open(args.config, "r") as f:
        config = json.load(f)

    train_cfg = config.get("training", {})
    target_lesion = str(train_cfg.get("target_lesion", "EX")).upper().strip()
    
    # Prefer CUDA, then Apple MPS (for Apple Silicon), then CPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    save_dir = Path(train_cfg.get("save_dir", "checkpoints/raw"))
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ask the Router for the mathematically perfect architecture & loss
    model = build_winning_model(target_lesion).to(device)
    criterion = get_winning_loss(target_lesion, config.get("loss", {})).to(device)
    
    optimizer = Adam(model.parameters(), lr=float(config.get("optimizer", {}).get("lr", 1e-4)))
    epochs = int(train_cfg.get("epochs", 50))
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    # 2. Single Run Setup (No Folds! 80/20 image-level split)
    print(f"Loading datasets for single run training...")
    train_dataset, val_dataset = make_train_val_datasets(
        root_dir=args.root,
        val_ratio=0.2,
        seed=42,
        patch_size=int(train_cfg.get("patch_size", 512)),
        patches_per_image=int(train_cfg.get("patches_per_image", 16)),
    )

    train_loader = DataLoader(train_dataset, batch_size=int(train_cfg.get("batch_size", 2)), shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    best_loss = float('inf')
    ckpt_path = save_dir / f"{target_lesion}_raw_best.pt"
    csv_path = save_dir / f"{target_lesion}_metrics_history.csv"

    # CSV is updated after every epoch so curves can be plotted while training is still running.
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "timestamp",
                "train_loss",
                "val_loss",
                "train_dice",
                "val_dice",
                "lr",
                "epoch_progress_percent",
            ],
        )
        writer.writeheader()

    target_idx = CLASS_TO_INDEX.get(target_lesion, 0)

    # 3. The Streamlined Training Loop
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_dice = 0.0
        num_train_batches = len(train_loader)

        # Training with optional gradient accumulation
        optimizer.zero_grad()
        for batch_idx, batch in enumerate(train_loader, start=1):
            images, masks = batch["image"].to(device), batch["mask"].to(device)
            # Isolate the target channel dynamically
            keep = batch["present"][:, target_idx] > 0.5   # skip images whose GT file is missing (not negatives)
            if not bool(keep.any()):
                continue
            images, masks = images[keep.to(device)], masks[keep.to(device)]
            target_mask = masks[:, target_idx : target_idx + 1, :, :]

            preds = model(images)
            loss = criterion(preds, target_mask)  # pos_weight is applied at pixel level inside the loss

            loss = loss / accumulation_steps
            loss.backward()
            if (batch_idx % accumulation_steps) == 0:
                optimizer.step()
                optimizer.zero_grad()

            running_loss += (loss.item() * accumulation_steps)
            running_dice += binary_dice_from_logits(preds.detach(), target_mask)

            progress_pct = (batch_idx / max(num_train_batches, 1)) * 100.0
            print(
                f"\rEpoch {epoch}/{epochs} - {progress_pct:6.2f}% "
                f"(batch {batch_idx}/{num_train_batches}) "
                f"Loss: {running_loss / batch_idx:.4f} "
                f"Dice: {running_dice / batch_idx:.4f}",
                end="",
                flush=True,
            )
        print()

        scheduler.step()
        train_loss = running_loss / len(train_loader)
        train_dice = running_dice / len(train_loader)

        # Validation 
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        n_val = 0
        with torch.no_grad():
            for batch in val_loader:
                images, masks = batch["image"].to(device), batch["mask"].to(device)
                if batch["present"][0, target_idx] < 0.5:
                    continue  # no annotation: excluded from validation
                n_val += 1
                target_mask = masks[:, target_idx : target_idx + 1, :, :]
                preds = model(images)
                vloss = criterion(preds, target_mask)
                val_loss += vloss.item()
                val_dice += binary_dice_from_logits(preds, target_mask)

        val_loss /= max(n_val, 1)
        val_dice /= max(n_val, 1)
        current_lr = float(optimizer.param_groups[0]["lr"])
        print(
            f"Epoch {epoch}/{epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} "
            f"- Train Dice: {train_dice:.4f} - Val Dice: {val_dice:.4f}"
        )

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "epoch",
                    "timestamp",
                    "train_loss",
                    "val_loss",
                    "train_dice",
                    "val_dice",
                    "lr",
                    "epoch_progress_percent",
                ],
            )
            writer.writerow(
                {
                    "epoch": epoch,
                    "timestamp": datetime.now().isoformat(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "train_dice": train_dice,
                    "val_dice": val_dice,
                    "lr": current_lr,
                    "epoch_progress_percent": 100.0,
                }
            )

        # Save Best
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), ckpt_path)
            print(f"--> Saved new best model to {ckpt_path}")

    print(f"Saved per-epoch metrics CSV to: {csv_path}")

if __name__ == "__main__":
    main()