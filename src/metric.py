import torch
import torch.nn.functional as F
import math
from typing import Optional

# FSIM metric via piq (optional)
try:
    import piq # pip install piq
except Exception:
    piq = None

# ---------------------------- Metrics ----------------------------
class Metrics:
    @staticmethod
    def psnr(sr: torch.Tensor, hr: torch.Tensor, eps: float = 1e-8) -> float:
        # Inputs in [0,1]
        mse = F.mse_loss(sr, hr, reduction='mean').item()
        if mse <= eps:
            return 100.0
        return 10.0 * math.log10(1.0 / mse)

    @staticmethod
    def fsim(sr: torch.Tensor, hr: torch.Tensor) -> Optional[float]:
        if piq is None:
            return None
        # piq.fsim expects [B,C,H,W], data_range
        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=False):
                val = piq.fsim(sr.float(), hr.float(), data_range=1.0) # returns mean over batch
        return float(val.item())