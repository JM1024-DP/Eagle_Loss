import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# ---------------------------- Dataset ----------------------------

IMG_EXTS = ('.jpg', '.JPG', '.jpeg', '.JPEG', '.png', '.PNG', '.bmp', '.BMP')

def _listdir_images(d):
    out = []
    for f in os.listdir(d):
        p = os.path.join(d, f)
        if not os.path.isfile(p):
            continue
        name_lower = f.lower()
        if name_lower.endswith(IMG_EXTS):
            out.append(p)
    return sorted(out)

class PairedSRDataset(Dataset):
    def __init__(self, lr_dir, hr_dir, augment=True):
        self.lr_paths = _listdir_images(lr_dir)
        self.hr_paths = _listdir_images(hr_dir)
        if len(self.lr_paths) == 0 or len(self.hr_paths) == 0:
            raise ValueError(f"No images found in {lr_dir} or {hr_dir}")

        # 파일명 기준 정렬/매칭 보정
        if len(self.lr_paths) != len(self.hr_paths) or any(
            os.path.splitext(os.path.basename(lr))[0] != os.path.splitext(os.path.basename(hr))[0]
            for lr, hr in zip(self.lr_paths, self.hr_paths)
        ):
            hr_map = {os.path.splitext(os.path.basename(p))[0]: p for p in self.hr_paths}
            try:
                self.hr_paths = [hr_map[os.path.splitext(os.path.basename(p))[0]] for p in self.lr_paths]
            except KeyError as e:
                raise RuntimeError(f"Filename mismatch between LR and HR: missing key {e}.")

        self.augment = augment
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.lr_paths)

    def __getitem__(self, idx):
        lr_path, hr_path = self.lr_paths[idx], self.hr_paths[idx]
        lr = Image.open(lr_path).convert('RGB')
        hr = Image.open(hr_path).convert('RGB')

        # horizontal/vertical flip augmentation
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