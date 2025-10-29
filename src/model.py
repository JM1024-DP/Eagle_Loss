import torch
import torch.nn as nn
import math

# ---------------------------- Model: EDSR ----------------------------
class ResidualBlock(nn.Module):
    def __init__(self, n_feats: int, res_scale: float = 0.1):
        super().__init__()
        self.res_scale = res_scale
        self.body = nn.Sequential(
        nn.Conv2d(n_feats, n_feats, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(n_feats, n_feats, 3, padding=1),
        )

    def forward(self, x):
        res = self.body(x) * self.res_scale
        return x + res

class Upsampler(nn.Sequential):
    def __init__(self, scale: int, n_feats: int):
        m = []
        if scale in (2, 4, 8):
            for _ in range(int(math.log(scale, 2))):
                m += [nn.Conv2d(n_feats, 4 * n_feats, 3, padding=1), nn.PixelShuffle(2)]
        elif scale == 3:
            m += [nn.Conv2d(n_feats, 9 * n_feats, 3, padding=1), nn.PixelShuffle(3)]
        else:
            raise ValueError(f"Unsupported scale: {scale}")
        super().__init__(*m)

class EDSR(nn.Module):
    def __init__(self, scale: int = 4, n_resblocks: int = 16, n_feats: int = 64, in_ch: int = 3, out_ch: int = 3, res_scale: float = 0.1):
        super().__init__()
        self.head = nn.Conv2d(in_ch, n_feats, 3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock(n_feats, res_scale=res_scale) for _ in range(n_resblocks)], nn.Conv2d(n_feats, n_feats, 3, padding=1))
        self.upsampler = Upsampler(scale, n_feats)
        self.tail = nn.Conv2d(n_feats, out_ch, 3, padding=1)
        
    def forward(self, x):
        x = self.head(x)
        res = self.body(x)
        res = res + x
        x = self.upsampler(res)
        x = self.tail(x)
        x = torch.clamp(x, 0.0, 1.0)
        return x