import argparse
import os

import cv2
import numpy as np
import torch

from config import cfg
from datasets.tusimple import IMAGENET_MEAN, IMAGENET_STD
from models.scnn import SCNNNet
from utils.visualize import save_pred_overlay


def main():
    parser = argparse.ArgumentParser(description="Run single-image SCNN lane mask inference.")
    parser.add_argument("--image", required=True, help="Path to input RGB/BGR image.")
    parser.add_argument("--ckpt", required=True, help="Path to model checkpoint (.pth).")
    parser.add_argument("--out", default="predict.png", help="Path to output overlay PNG.")
    parser.add_argument("--thresh", type=float, default=0.5, help="Sigmoid threshold for lane pixels.")
    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {args.ckpt}")

    img_bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SCNNNet(rows=True, cols=True, pretrained_backbone=False).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (cfg.img_width, cfg.img_height), interpolation=cv2.INTER_LINEAR)
    inp = img_resized.astype(np.float32) / 255.0
    inp = (inp - IMAGENET_MEAN) / IMAGENET_STD
    inp = np.transpose(inp, (2, 0, 1))[None, ...]
    inp_tensor = torch.from_numpy(inp).float().to(device)

    with torch.no_grad():
        logits = model(inp_tensor)
    save_pred_overlay(inp_tensor.cpu(), logits.cpu(), args.out, thresh=args.thresh)

    print(f"Saved overlay to {args.out}")


if __name__ == "__main__":
    main()
