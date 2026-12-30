import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class LaneDataset(Dataset):
    def __init__(self, data_root, split_list, img_size=(288, 800), augment=False):
        self.root = data_root
        self.img_dir = os.path.join(data_root, "images")
        self.mask_dir = os.path.join(data_root, "masks")
        self.img_h, self.img_w = img_size
        self.augment = augment
        with open(os.path.join(data_root, split_list), "r") as f:
            self.items = [x.strip() for x in f if x.strip()]

    def __len__(self):
        return len(self.items)

    def _read_img_mask(self, name):
        img_path = os.path.join(self.img_dir, name)
        base = os.path.splitext(name)[0]
        mask_path = os.path.join(self.mask_dir, base + ".png")

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(mask_path)

        img = cv2.resize(img, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.img_w, self.img_h), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.float32)

        # Use torch RNG so multi-worker DataLoader workers get independent flips.
        if self.augment and torch.rand(1).item() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1, :])
            mask = np.ascontiguousarray(mask[:, ::-1])

        img = img.astype(np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        img = np.transpose(img, (2, 0, 1))
        mask = mask[None, :, :]

        return torch.from_numpy(img), torch.from_numpy(mask)

    def __getitem__(self, idx):
        name = self.items[idx]
        img, mask = self._read_img_mask(name)
        return {"image": img.float(), "mask": mask.float(), "name": name}


def make_val_loader(cfg):
    """Build only the validation DataLoader (does not require train_list)."""
    va = LaneDataset(cfg.data_root, cfg.val_list, (cfg.img_height, cfg.img_width), augment=False)
    return DataLoader(
        va,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def make_loaders(cfg, augment_train=True):
    """Build training and validation DataLoaders."""
    tr = LaneDataset(cfg.data_root, cfg.train_list, (cfg.img_height, cfg.img_width), augment=augment_train)
    train_loader = DataLoader(
        tr,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = make_val_loader(cfg)
    return train_loader, val_loader
