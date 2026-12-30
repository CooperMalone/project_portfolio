# config.py
from dataclasses import dataclass
import os


@dataclass
class Config:
    # --- DATA ---
    # Root of organized CULane data (images/, masks/, train.txt, val.txt)
    data_root: str = os.environ.get("CULANE_ROOT", "./data/culane")
    train_list: str = os.environ.get("CULANE_TRAIN_LIST", "train.txt")
    val_list: str = os.environ.get("CULANE_VAL_LIST", "val.txt")

    # Image size (H, W)
    img_height: int = 288
    img_width: int = 800

    # --- TRAINING ---
    epochs: int = 96
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    amp: bool = True            # mixed precision on GPU
    seed: int = 42

    # DataLoader workers (set to match your CPU/sbatch allocation)
    num_workers: int = 8
    # Save checkpoints/PNGs every N epochs
    save_every: int = 1

    # --- OUTPUTS ---
    # Where to write ep*.png and ep*.pth
    resume_ckpt: str = os.environ.get("RESUME_CKPT", "")
    out_dir: str = os.environ.get("OUT_DIR", "./runs/scnn")


# required by train.py / eval.py / info.py
cfg = Config()
