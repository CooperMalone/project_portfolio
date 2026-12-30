import argparse
import csv
import glob
import os
from pathlib import Path
import re

import numpy as np
import torch
from tqdm import tqdm

from config import cfg
from datasets.tusimple import make_val_loader
from models.scnn import SCNNNet
from utils.metrics import bce_dice, f1_score, sigmoid_miou


def main():
    parser = argparse.ArgumentParser(
        description="Re-evaluate saved ep*.pth checkpoints on the validation split."
    )
    parser.add_argument("--run-dir", default=cfg.out_dir, help="Directory containing ep*.pth checkpoints.")
    parser.add_argument("--data-root", default=cfg.data_root, help="Root of CULane dataset.")
    parser.add_argument("--val-list", default=cfg.val_list, help="Validation list path (relative to data-root or absolute).")
    parser.add_argument("--csv-out", default="plots/recomputed_metrics.csv", help="Output CSV path.")
    parser.add_argument("--png-out", default=None, help="Output plot PNG path (defaults to --csv-out with .png suffix).")
    parser.add_argument("--eval-every", type=int, default=1, help="Evaluate every Nth checkpoint.")
    parser.add_argument("--val-max-batches", type=int, default=0, help="Max validation batches per checkpoint (0 = full val).")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker count.")
    args = parser.parse_args()

    cfg.data_root = args.data_root
    cfg.val_list = args.val_list
    cfg.num_workers = args.num_workers

    # Keep CPU threads light when running standalone evals
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} | cuda={torch.cuda.is_available()}", flush=True)

    ckpts = sorted(
        (
            p
            for p in glob.glob(os.path.join(args.run_dir, "ep*.pth"))
            if re.search(r"ep(\d+)\.pth$", p)
        ),
        key=lambda p: int(re.search(r"ep(\d+)\.pth$", p).group(1)),
    )
    if not ckpts:
        raise FileNotFoundError(f"No ep*.pth checkpoints found in '{args.run_dir}'")

    val_loader = make_val_loader(cfg)
    print(f"val batches total: {len(val_loader)}", flush=True)

    model = SCNNNet(rows=True, cols=True, pretrained_backbone=False).to(device)
    model.eval()

    csv_path = Path(args.csv_out)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = Path(args.png_out) if args.png_out else csv_path.with_suffix(".png")
    png_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["epoch", "val_loss", "miou", "f1"]
    recs = []
    # Write fresh so re-running never appends duplicate epoch rows
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        with torch.inference_mode():
            for i, ck in enumerate(ckpts, start=1):
                if (i - 1) % max(args.eval_every, 1) != 0:
                    continue
                m = re.search(r"ep(\d+)\.pth$", ck)
                ep = int(m.group(1)) if m else -1
                print(f"\n=== EVAL epoch {ep} from {os.path.basename(ck)} ===", flush=True)

                try:
                    state = torch.load(ck, map_location=device)
                    state_dict = state["model"] if isinstance(state, dict) and "model" in state else state
                    model.load_state_dict(state_dict, strict=True)
                except Exception as e:
                    print(f"!! skip {ck}: load error: {e}", flush=True)
                    continue

                v_losses, v_ious, v_f1s = [], [], []
                for b_i, batch in enumerate(tqdm(val_loader, desc=f"epoch {ep} eval", leave=False)):
                    img = batch["image"].to(device, non_blocking=(device.type == "cuda"))
                    mask = batch["mask"].to(device, non_blocking=(device.type == "cuda"))
                    logits = model(img)
                    v_losses.append(bce_dice(logits, mask).item())
                    v_ious.append(sigmoid_miou(logits, mask).item())
                    v_f1s.append(f1_score(logits, mask).item())

                    if args.val_max_batches and (b_i + 1) >= args.val_max_batches:
                        break

                rec = {
                    "epoch": ep,
                    "val_loss": float(np.mean(v_losses)) if v_losses else float("nan"),
                    "miou": float(np.mean(v_ious)) if v_ious else float("nan"),
                    "f1": float(np.mean(v_f1s)) if v_f1s else float("nan"),
                }
                print(
                    f"epoch {ep}: val_loss={rec['val_loss']:.4f} "
                    f"mIoU={rec['miou']:.4f} F1={rec['f1']:.4f}",
                    flush=True,
                )
                recs.append(rec)

                writer.writerow(rec)
                f.flush()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if recs:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            recs = sorted(recs, key=lambda r: r["epoch"])
            xs = [r["epoch"] for r in recs]
            miou = [r["miou"] for r in recs]
            f1 = [r["f1"] for r in recs]
            vls = [r["val_loss"] for r in recs]
            plt.figure()
            plt.plot(xs, miou, label="mIoU")
            plt.plot(xs, f1, label="F1")
            plt.plot(xs, vls, label="Val Loss")
            plt.xlabel("Epoch")
            plt.title("Validation metrics vs epoch (recomputed)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(png_path, dpi=160)
            plt.close()
            print(f"\nSaved: {csv_path}\nSaved: {png_path}", flush=True)
        except Exception as e:
            print(f"(plot skipped) {e}", flush=True)


if __name__ == "__main__":
    main()
