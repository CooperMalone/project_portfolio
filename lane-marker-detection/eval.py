import argparse
import glob
import os
import re
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

from config import cfg
from datasets.tusimple import make_val_loader
from models.scnn import SCNNNet
from utils.metrics import f1_score, sigmoid_miou


def _resolve_ckpt(cli_ckpt: Optional[str], out_dir: str) -> str:
    explicit = (cli_ckpt or os.environ.get("EVAL_CKPT", "")).strip()
    if explicit:
        if not os.path.exists(explicit):
            raise FileNotFoundError(f"Checkpoint not found: {explicit}")
        return explicit

    best_path = os.path.join(out_dir, "best.pth")
    if os.path.exists(best_path):
        return best_path

    ep_ckpts = sorted(
        (
            p
            for p in glob.glob(os.path.join(out_dir, "ep*.pth"))
            if re.search(r"ep(\d+)\.pth$", p)
        ),
        key=lambda p: int(re.search(r"ep(\d+)\.pth$", p).group(1)),
    )
    if ep_ckpts:
        return ep_ckpts[-1]

    raise FileNotFoundError(
        f"No checkpoint found in '{out_dir}' (looked for best.pth or ep*.pth). "
        "Pass --ckpt PATH or set EVAL_CKPT."
    )


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained SCNN checkpoint on validation data.")
    parser.add_argument(
        "--ckpt",
        default=None,
        help="Path to checkpoint (.pth). Defaults to EVAL_CKPT, best.pth, or latest ep*.pth in cfg.out_dir.",
    )
    parser.add_argument("--data-root", default=None, help="Override cfg.data_root.")
    parser.add_argument("--val-list", default=None, help="Override cfg.val_list.")
    args = parser.parse_args()

    if args.data_root:
        cfg.data_root = args.data_root
    if args.val_list:
        cfg.val_list = args.val_list

    ckpt_path = _resolve_ckpt(args.ckpt, cfg.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_loader = make_val_loader(cfg)

    model = SCNNNet(rows=True, cols=True, pretrained_backbone=False).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    print(f"Evaluating {ckpt_path} on {len(val_loader)} batches ({device})")
    ious, f1s = [], []
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Eval"):
            img = batch["image"].to(device, non_blocking=(device.type == "cuda"))
            mask = batch["mask"].to(device, non_blocking=(device.type == "cuda"))
            logits = model(img)
            ious.append(sigmoid_miou(logits, mask).item())
            f1s.append(f1_score(logits, mask).item())

    print(f"Validation mIoU: {np.mean(ious):.4f}  F1: {np.mean(f1s):.4f}")


if __name__ == "__main__":
    main()
