import argparse
from trainer import TrainConfig

# ---------------------------- CLI ----------------------------
def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument('--train_lr', type=str, required=True)
    p.add_argument('--train_hr', type=str, required=True)
    p.add_argument('--val_lr', type=str, required=True)
    p.add_argument('--val_hr', type=str, required=True)
    p.add_argument('--save_dir', type=str, default='runs/edsr_eagle')
    p.add_argument('--scale', type=int, default=4)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--wd', type=float, default=1e-4)
    p.add_argument('--eagle_weight', type=float, default=0.1)
    p.add_argument('--eagle_patch_size', type=int, default=8)
    p.add_argument('--eagle_cutoff', type=float, default=0.5)
    p.add_argument('--eagle_cpu', action='store_true')
    p.add_argument('--y_only_eagle', action='store_true')
    p.add_argument('--no_amp', action='store_true')
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--n_resblocks', type=int, default=16)
    p.add_argument('--n_feats', type=int, default=64)
    p.add_argument('--res_scale', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=42)

    args = p.parse_args()
    cfg = TrainConfig(
        train_lr=args.train_lr,
        train_hr=args.train_hr,
        val_lr=args.val_lr,
        val_hr=args.val_hr,
        save_dir=args.save_dir,
        scale=args.scale,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.wd,
        eagle_weight=args.eagle_weight,
        y_only_eagle=args.y_only_eagle,
        eagle_patch_size=args.eagle_patch_size,
        eagle_cutoff=args.eagle_cutoff,
        eagle_cpu=args.eagle_cpu,
        n_resblocks=args.n_resblocks,
        n_feats=args.n_feats,
        res_scale=args.res_scale,
        patience=args.patience,
        seed=args.seed,
        amp=(not args.no_amp),
    )
    return cfg