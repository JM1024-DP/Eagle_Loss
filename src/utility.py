import numpy as np
import torch
import os

# ---------------------------- Utility ----------------------------
def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def rgb_to_y(img: torch.Tensor) -> torch.Tensor:
    # Convert normalized RGB [0,1] tensor (B,3,H,W) to Y channel (B,1,H,W).
    # BT.601 luma approximation in [0,1].
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y