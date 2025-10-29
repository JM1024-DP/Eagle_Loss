import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# ---------------------------- Dataset ----------------------------
class PairedSRDataset(Dataset):
    def __init__(self, lr_dir: str, hr_dir: str, augment: bool = True):
        self.lr_paths = sorted([os.path.join(lr_dir, f) for f in os.listdir(lr_dir) if f.lower().endswith((".png",".jpg",".jpeg",".bmp"))])
        self.hr_paths = sorted([os.path.join(hr_dir, f) for f in os.listdir(hr_dir) if f.lower().endswith((".png",".jpg",".jpeg",".bmp"))])
        assert len(self.lr_paths) == len(self.hr_paths) and len(self.lr_paths) > 0, "LR/HR count mismatch or empty dataset"

        # match by filename without extension if lists differ in order
        if any(os.path.splitext(os.path.basename(lr))[0] != os.path.splitext(os.path.basename(hr))[0] for lr, hr in zip(self.lr_paths, self.hr_paths)):
            # build a name->path map to realign
            hr_map = {os.path.splitext(os.path.basename(p))[0]: p for p in self.hr_paths}
            self.hr_paths = [hr_map[os.path.splitext(os.path.basename(p))[0]] for p in self.lr_paths]
            self.augment = augment
            self.to_tensor = transforms.ToTensor() # converts to [0,1]

    def __len__(self):
        return len(self.lr_paths)

    def __getitem__(self, idx):
        lr_path, hr_path = self.lr_paths[idx], self.hr_paths[idx]
        lr = Image.open(lr_path).convert('RGB')
        hr = Image.open(hr_path).convert('RGB')
        if self.augment:
            if np.random.rand() < 0.5:
                lr = lr.transpose(Image.FLIP_LEFT_RIGHT)
                hr = hr.transpose(Image.FLIP_LEFT_RIGHT)
            if np.random.rand() < 0.5:
                lr = lr.transpose(Image.FLIP_TOP_BOTTOM)
                hr = hr.transpose(Image.FLIP_TOP_BOTTOM)
        lr = self.to_tensor(lr)
        hr = self.to_tensor(hr)
        return lr, hr