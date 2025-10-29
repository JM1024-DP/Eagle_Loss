import torch
import torch.nn as nn
import time
import numpy as np
import os
import torchvision.utils as vutils
import logging
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from typing import Optional, Tuple, List
from metric import Metrics
from dataclasses import dataclass
from torch.utils.data import DataLoader
from utility import set_seed, ensure_dir, rgb_to_y
from dataset import PairedSRDataset
from model import EDSR

try:
    from loss.eagle_loss import Eagle_Loss # adjust if your package exposes a different path/class name
except Exception as e:
    EagleLoss = None
    _EAGLE_IMPORT_ERR = e

# ---------------------------- Trainer ----------------------------
@dataclass
class TrainConfig:
    train_lr: str
    train_hr: str
    val_lr: str
    val_hr: str
    save_dir: str = 'runs/edsr_eagle'
    scale: int = 4
    batch_size: int = 16
    num_workers: int = 4
    epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 1e-4
    eagle_weight: float = 0.1
    y_only_eagle: bool = False
    eagle_patch_size: int = 8
    eagle_cutoff: float = 0.5
    eagle_cpu: bool = False
    n_resblocks: int = 16
    n_feats: int = 64
    res_scale: float = 0.1
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    seed: int = 42
    patience: int = 20  # early stopping patience (epochs)
    amp: bool = True

class EarlyStopper:
    def __init__(self, patience: int = 10, mode: str = 'max'):
        self.patience = patience
        self.mode = mode
        self.best = -float('inf') if mode == 'max' else float('inf')
        self.bad_epochs = 0
        self.should_stop = False

    def step(self, val: float) -> bool:
        improved = (val > self.best) if self.mode == 'max' else (val < self.best)
        if improved:
            self.best = val
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                self.should_stop = True
        return self.should_stop

class SRTrainer:
    def __init__(self, cfg: TrainConfig):
        set_seed(cfg.seed)
        ensure_dir(cfg.save_dir)
        self.cfg = cfg

        # Data
        train_set = PairedSRDataset(cfg.train_lr, cfg.train_hr, augment=True)
        val_set = PairedSRDataset(cfg.val_lr, cfg.val_hr, augment=False)
        self.train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
        self.val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)

        # Model
        self.model = EDSR(scale=cfg.scale, n_resblocks=cfg.n_resblocks, n_feats=cfg.n_feats, res_scale=cfg.res_scale).to(cfg.device)

        # Losses
        if Eagle_Loss is None:
            raise ImportError(f"Failed to import Eagle_Loss. Original error: {_EAGLE_IMPORT_ERR} Make sure src / eagle_loss.py is importable.")
        self.eagle = Eagle_Loss(
            patch_size=self.cfg.eagle_patch_size,
            cpu=self.cfg.eagle_cpu,
            cutoff=self.cfg.eagle_cutoff,
        ).to(cfg.device)
        self.l1 = nn.L1Loss().to(cfg.device)

        # Optim & AMP
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.cfg.amp)

        # Early stopping
        self.early = EarlyStopper(patience=cfg.patience, mode='max')

        # Logging
        self.best_psnr = -1.0
        self.best_fsim = -1.0
        self.start_time = time.time()

        # curves history
        self.loss_history = []
        self.psnr_history = []
        self.fsim_history = []

        # ---------------------- Logging to file ----------------------
        log_path = Path(cfg.save_dir) / "train.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger("SRTrainer")
        self.logger.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s - %(message)s")

        # 파일 핸들러
        fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        fh.setFormatter(formatter)
        self.logger.addHandler(fh)

        # 콘솔 출력도 유지
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        self.logger.addHandler(ch)

        self.logger.info(f"TrainConfig: {cfg}")
        self.tb = SummaryWriter(log_dir=cfg.save_dir)
        # -------------------------------------------------------------

    def train(self):
        for epoch in range(1, self.cfg.epochs + 1):
            train_loss = self._train_one_epoch(epoch)
            val_psnr, val_fsim = self._validate(epoch)

            # record curves
            self.loss_history.append(train_loss)
            self.psnr_history.append(val_psnr)
            self.fsim_history.append(val_fsim if val_fsim is not None else 0.0)

            # [TB] 스칼라 기록
            self.tb.add_scalar("Train/Loss", train_loss, epoch)
            self.tb.add_scalar("Val/PSNR", val_psnr, epoch)
            if val_fsim is not None:
                self.tb.add_scalar("Val/FSIM", val_fsim, epoch)

            # Best 갱신 로직: PSNR/FSIM 모두 추적
            improved_psnr = val_psnr > self.best_psnr
            improved_fsim = (val_fsim is not None) and (val_fsim > self.best_fsim)

            if improved_psnr:
                self.best_psnr = val_psnr
                self._save_checkpoint(epoch, best=True, tag='best_psnr')  # [FSIM] 태그 추가

            if improved_fsim:
                self.best_fsim = val_fsim
                self._save_checkpoint(epoch, best=True, tag='best_fsim')  # [FSIM] FSIM 최고치도 저장

            # 어느 한쪽이라도 개선 시 통합 best 체크포인트도 갱신
            if improved_psnr or improved_fsim:
                self._save_checkpoint(epoch, best=True, tag='best')

            # Early stopping on PSNR
            if self.early.step(val_psnr):
                print(
                    f"[EarlyStopping] Stop at epoch {epoch}. Best PSNR: {self.best_psnr:.3f} dB | Best FSIM: {self.best_fsim:.4f if self.best_fsim>=0 else float('nan')}")
                break
        # Save final
        self._save_checkpoint(epoch, best=False)
        # Save training curves
        self._save_training_curves(self.loss_history, self.psnr_history, self.fsim_history)

        self.tb.close()
        self.logger.info("Training completed. Curves saved.")

    def _train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        running = 0.0
        for i, (lr, hr) in enumerate(self.train_loader):
            lr, hr = lr.to(self.cfg.device, non_blocking=True), hr.to(self.cfg.device, non_blocking=True)
            self.opt.zero_grad(set_to_none=True)

            # modle/L1 : AMP (FP16/BF16)
            with torch.amp.autocast('cuda', enabled=self.cfg.amp):
                sr = self.model(lr)
                loss_l1 = self.l1(sr, hr)
            # Eagleloss는 cuFFT FP16 → FP32
            with torch.amp.autocast('cuda', enabled=False):
                if self.cfg.y_only_eagle:
                    loss_eagle = self.eagle(rgb_to_y(sr.float()), rgb_to_y(hr.float()))
                else:
                    loss_eagle = self.eagle(sr.float(), hr.float())
            loss = loss_l1 + self.cfg.eagle_weight * loss_eagle

            self.scaler.scale(loss).backward()
            self.scaler.step(self.opt)
            self.scaler.update()

            running += loss.item()
            if (i + 1) % 50 == 0:
                self.logger.info(f"Epoch {epoch} | Iter {i+1}/{len(self.train_loader)} | Loss {running/(i+1):.4f}")
        avg = running / max(1, len(self.train_loader))
        self.logger.info(f"Epoch {epoch} Train Loss: {avg:.4f}")
        return avg

    @torch.no_grad()
    def _validate(self, epoch: int) -> Tuple[float, Optional[float]]:
        self.model.eval()
        psnrs: List[float] = []
        fsims: List[float] = []
        sr_list, hr_list, lr_list = [], [], []

        for lr, hr in self.val_loader:
            lr, hr = lr.to(self.cfg.device, non_blocking=True), hr.to(self.cfg.device, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=self.cfg.amp):
                sr = self.model(lr)
            # Metrics on Y channel by convention for PSNR; FSIM computed on RGB unless you prefer Y
            psnrs.append(Metrics.psnr(rgb_to_y(sr), rgb_to_y(hr)))
            # [FSIM] FSIM 항상 시도 (piq 미설치 시 None 처리)
            fs_val = Metrics.fsim(sr, hr)
            if fs_val is not None:
                fsims.append(fs_val)
            sr_list.append(sr.cpu())
            hr_list.append(hr.cpu())
            lr_list.append(lr.cpu())

        val_psnr = float(np.mean(psnrs)) if psnrs else 0.0
        val_fsim = float(np.mean(fsims)) if fsims else None
        if val_fsim is not None:
            self.logger.info(f"Val PSNR: {val_psnr:.3f} | FSIM: {val_fsim:.4f}")
        else:
            self.logger.info(f"Val PSNR: {val_psnr:.3f} | FSIM: None")

        improved_psnr = val_psnr > self.best_psnr
        improved_fsim = (val_fsim is not None) and (val_fsim > self.best_fsim)

        if improved_psnr:
            save_path = os.path.join(self.cfg.save_dir, 'best_psnr_imgs')
            ensure_dir(save_path)
            for i, sr in enumerate(sr_list):
                vutils.save_image(sr, os.path.join(save_path, f"img{i:03d}.png"))
            self.logger.info(f"[Saved SR] Best PSNR images -> {save_path}")

        if improved_fsim:
            save_path = os.path.join(self.cfg.save_dir, 'best_fsim_imgs')
            ensure_dir(save_path)
            for i, sr in enumerate(sr_list):
                vutils.save_image(sr, os.path.join(save_path, f"img{i:03d}.png"))
            self.logger.info(f"[Saved SR] Best FSIM images -> {save_path}")

        return val_psnr, val_fsim

    def _save_checkpoint(self, epoch: int, best: bool = False, tag: str = 'last'):
        # [FSIM] 태그 기반 파일명 및 FSIM 베스트 저장
        label = tag if best else 'last'
        path = os.path.join(self.cfg.save_dir, f"ckpt_{label}.pth")
        torch.save({
            'epoch': epoch,
            'model_state': self.model.state_dict(),
            'opt_state': self.opt.state_dict(),
            'best_psnr': self.best_psnr,
            'best_fsim': self.best_fsim,
            'cfg': self.cfg.__dict__,
        }, path)
        self.logger.info(f"Saved checkpoint: {path}")

        # ---------------------- save training curve ----------------------
    def _save_training_curves(self, losses, psnrs, fsims):
        plt.figure()
        plt.plot(losses, label="Train Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss Curve")
        plt.legend()
        plt.grid(True)
        plt.savefig(Path(self.cfg.save_dir) / "train_loss_curve.png")
        plt.close()

        plt.figure()
        plt.plot(psnrs, label="Val PSNR (dB)")
        if fsims:
            plt.plot(fsims, label="Val FSIM")
        plt.xlabel("Epoch")
        plt.title("Validation Metrics")
        plt.legend()
        plt.grid(True)
        plt.savefig(Path(self.cfg.save_dir) / "val_metrics_curve.png")
        plt.close()
        # ----------------------------------------------------------------