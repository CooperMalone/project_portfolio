import torch
import torch.nn.functional as F


def sigmoid_miou(logits, target, eps=1e-6):
    """Mean per-image IoU at threshold 0.5 over logits/target of shape (B, 1, H, W).

    If both prediction and target are empty for an image (union == 0), IoU is 1.0.
    Note: historical plots/recomputed_metrics.csv used raw `union + eps`, which
    scored empty-empty pairs as 0.0.
    """
    pred = (torch.sigmoid(logits) > 0.5).float()
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = (pred + target - pred * target).sum(dim=(1, 2, 3))
    iou = torch.where(union > 0, inter / union.clamp(min=eps), torch.ones_like(inter))
    return iou.mean()


def f1_score(logits, target, eps=1e-6):
    """Mean per-image F1 at threshold 0.5 over logits/target of shape (B, 1, H, W).

    If both prediction and target are empty for an image (2*TP+FP+FN == 0), F1 is 1.0.
    Note: historical plots/recomputed_metrics.csv used raw `denom + eps`, which
    scored empty-empty pairs as 0.0.
    """
    pred = (torch.sigmoid(logits) > 0.5).float()
    tp = (pred * target).sum(dim=(1, 2, 3))
    fp = (pred * (1 - target)).sum(dim=(1, 2, 3))
    fn = ((1 - pred) * target).sum(dim=(1, 2, 3))
    denom = 2 * tp + fp + fn
    f1 = torch.where(denom > 0, (2 * tp) / denom.clamp(min=eps), torch.ones_like(tp))
    return f1.mean()


def dice_loss(logits, target, eps=1e-6):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(1, 2, 3))
    den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    return 1 - (num / den).mean()


def bce_dice(logits, target):
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)
