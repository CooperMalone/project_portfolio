import csv
import json
import os
import random

import numpy as np
import torch
from tqdm import tqdm

from config import cfg
from datasets.tusimple import make_loaders
from models.scnn import SCNNNet
from utils.metrics import bce_dice, f1_score, sigmoid_miou
from utils.visualize import save_pred_overlay

torch.backends.cudnn.benchmark = True

CSV_FIELDS = ["epoch", "train_loss", "val_loss", "miou", "f1"]


def set_seed(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def _make_grad_scaler(device_type: str, enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device_type, enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _init_writers(out_dir: str):
    """Create/open metrics files."""
    os.makedirs(out_dir, exist_ok=True)
    jsonl_path = os.path.join(out_dir, "metrics.jsonl")
    csv_path = os.path.join(out_dir, "metrics.csv")

    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader()
    return jsonl_path, csv_path


def main():
    set_seed(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.amp and device.type == "cuda")
    print(f"Using device: {device} (amp={use_amp})")

    # --- Data ---
    train_loader, val_loader = make_loaders(cfg, augment_train=True)
    print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # --- Model/optim ---
    model = SCNNNet(rows=True, cols=True, pretrained_backbone=True).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = _make_grad_scaler(device.type, enabled=use_amp)

    # --- Logging sinks ---
    jsonl_path, csv_path = _init_writers(cfg.out_dir)

    # --- Optional resume from checkpoint ---
    start_epoch = 1
    resume_ckpt = os.environ.get("RESUME_CKPT", "").strip() or getattr(cfg, "resume_ckpt", "").strip()
    if resume_ckpt and os.path.exists(resume_ckpt):
        print(f"Resuming from checkpoint: {resume_ckpt}")
        ckpt = torch.load(resume_ckpt, map_location=device)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"], strict=True)
            if "optim" in ckpt:
                optim.load_state_dict(ckpt["optim"])
            if "scaler" in ckpt and use_amp:
                scaler.load_state_dict(ckpt["scaler"])
            start_epoch = int(ckpt.get("epoch", 0)) + 1
        else:
            model.load_state_dict(ckpt, strict=True)
        print(f"→ Loaded epoch {start_epoch - 1}")
    else:
        if resume_ckpt:
            print(f"⚠️ resume_ckpt set but not found: {resume_ckpt} — starting fresh.")
        else:
            print("Starting fresh (no resume).")

    # --- Training loop ---
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        pbar = tqdm(train_loader, desc=f"Train {epoch}/{cfg.epochs}")
        for batch in pbar:
            img = batch["image"].to(device, non_blocking=(device.type == "cuda"))
            mask = batch["mask"].to(device, non_blocking=(device.type == "cuda"))

            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(img)
                loss = bce_dice(logits, mask)

            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()

            running_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{running_loss / n_batches:.4f}")

        train_loss = running_loss / max(n_batches, 1)

        # Validate
        model.eval()
        v_losses, v_ious, v_f1s = [], [], []
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                img = batch["image"].to(device, non_blocking=(device.type == "cuda"))
                mask = batch["mask"].to(device, non_blocking=(device.type == "cuda"))
                logits = model(img)
                v_losses.append(bce_dice(logits, mask).item())
                v_ious.append(sigmoid_miou(logits, mask).item())
                v_f1s.append(f1_score(logits, mask).item())

                if i < 2:
                    save_pred_overlay(
                        batch["image"],
                        logits,
                        os.path.join(cfg.out_dir, f"ep{epoch}_ex{i}.png"),
                    )

        miou = float(np.mean(v_ious))
        f1 = float(np.mean(v_f1s))
        vloss = float(np.mean(v_losses))

        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} "
            f"val_loss={vloss:.4f} mIoU={miou:.4f} F1={f1:.4f}"
        )

        rec = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": vloss,
            "miou": miou,
            "f1": f1,
        }
        with open(jsonl_path, "a") as jf:
            jf.write(json.dumps(rec) + "\n")
        with open(csv_path, "a", newline="") as cf:
            w = csv.DictWriter(cf, fieldnames=CSV_FIELDS)
            w.writerow(rec)

        if epoch % cfg.save_every == 0:
            ep_path = os.path.join(cfg.out_dir, f"ep{epoch}.pth")
            torch.save(
                {
                    "model": model.state_dict(),
                    "optim": optim.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch,
                },
                ep_path,
            )
            print(f"Saved checkpoint: {ep_path}")

    print("Training complete.")


if __name__ == "__main__":
    main()
