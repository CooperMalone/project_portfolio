import os
import cv2
import numpy as np
import torch

from datasets.tusimple import IMAGENET_MEAN, IMAGENET_STD


def overlay_mask(rgb, mask, alpha=0.5):
    """Overlay a binary lane mask (0/1 or 0/255) in green onto an HxWx3 uint8 RGB image."""
    color = np.zeros_like(rgb)
    color[..., 1] = 255  # green overlay
    mask3 = np.repeat(mask[..., None], 3, axis=2)
    out = cv2.addWeighted(rgb, 1.0, color, alpha, 0)
    return np.where(mask3 > 0, out, rgb)


@torch.no_grad()
def save_pred_overlay(img_tensor, logit_tensor, save_path, thresh=0.5):
    """Unnormalize the first image in a batch and save its predicted mask overlay."""
    x = img_tensor[0].cpu().numpy().transpose(1, 2, 0)  # HWC
    x = x * IMAGENET_STD + IMAGENET_MEAN
    x = np.clip(x * 255, 0, 255).astype(np.uint8)

    pred = (torch.sigmoid(logit_tensor[0]) > thresh).cpu().numpy()[0]  # HxW
    over = overlay_mask(x, pred.astype(np.uint8))
    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    cv2.imwrite(save_path, cv2.cvtColor(over, cv2.COLOR_RGB2BGR))
