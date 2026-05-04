"""Single experiment training entry point.

Run from the snakeskin_fgvc/ directory:

    python scripts/train.py                                     # uses base.yaml defaults
    python scripts/train.py +experiment=in1k_linear_smoke       # smoke test, 1 epoch
    python scripts/train.py backbone=dinov2_vitb14 adapter=lora seed=123
    python scripts/train.py training.epochs=50 wandb.enabled=true
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make 'src' importable when running from the project root.
sys.path.insert(0, str(Path(__file__).parent.parent))

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.optim import AdamW

from src.data.dataset import (
    SnakeSkinDataset,
    build_dataloader,
    build_or_load_splits,
)
from src.data.transforms import (
    build_train_transform,
    build_val_transform,
    normalization_for_backbone,
)
from src.models.backbones import build_backbone
from src.models.classifier import build_classifier, count_trainable_params
from src.training.losses import build_loss
from src.training.scheduler import build_cosine_with_warmup
from src.training.trainer import Trainer
from src.utils.logging import get_logger
from src.utils.seed import set_seed


@hydra.main(config_path="../configs", config_name="base", version_base="1.3")
def main(cfg: DictConfig) -> None:
    logger = get_logger("train")
    set_seed(cfg.seed)

    logger.info("Config:\n" + OmegaConf.to_yaml(cfg))

    data_root = Path(cfg.data.root)
    splits_dir = Path(cfg.data.splits_dir)

    # Output path: runs/{backbone}_{adapter}/{seed}/
    exp_name = f"{cfg.backbone.name}_{cfg.adapter.name}"
    output_dir = Path(cfg.output.runs_dir) / exp_name / str(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ── Data ────────────────────────────────────────────────────────────────
    splits = build_or_load_splits(
        root=data_root,
        splits_dir=splits_dir,
        seed=cfg.seed,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
    )
    class_names = splits["classes"]
    logger.info(
        f"Dataset: {len(class_names)} classes | "
        f"train={len(splits['train'])} val={len(splits['val'])} "
        f"test={len(splits['test'])}"
    )

    norm = normalization_for_backbone(cfg.backbone.name)
    train_transform = build_train_transform(cfg.data.image_size, normalization=norm)
    val_transform = build_val_transform(cfg.data.image_size, normalization=norm)

    train_ds = SnakeSkinDataset(data_root, splits, "train", transform=train_transform)
    val_ds = SnakeSkinDataset(data_root, splits, "val", transform=val_transform)
    test_ds = SnakeSkinDataset(data_root, splits, "test", transform=val_transform)

    train_loader = build_dataloader(
        train_ds,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        use_balanced_sampler=cfg.data.use_balanced_sampler,
        num_workers=cfg.data.num_workers,
        drop_last=True,
    )
    val_loader = build_dataloader(
        val_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
    )
    test_loader = build_dataloader(
        test_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
    )

    # ── Model ───────────────────────────────────────────────────────────────
    backbone = build_backbone(cfg.backbone)
    # Pass full adapter config so rank/alpha/etc. are respected
    model = build_classifier(backbone, len(class_names), cfg.adapter)

    param_info = count_trainable_params(model)
    logger.info(
        f"Trainable params: {param_info['trainable']:,} / {param_info['total']:,} "
        f"({param_info['trainable_pct']:.2f}%)"
    )

    # ── Optimiser & schedule ─────────────────────────────────────────────────
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(
        trainable_params,
        lr=cfg.training.optimizer.lr,
        weight_decay=cfg.training.optimizer.weight_decay,
    )
    scheduler = build_cosine_with_warmup(
        optimizer,
        warmup_epochs=cfg.training.scheduler.warmup_epochs,
        total_epochs=cfg.training.epochs,
    )
    criterion = build_loss(
        name=cfg.training.loss.name,
        label_smoothing=cfg.training.loss.label_smoothing,
    )

    # Save a copy of the resolved config alongside experiment outputs.
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output_dir / "config.yaml")

    # ── Train ────────────────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        cfg=cfg,
        output_dir=output_dir,
        device=device,
        class_names=class_names,
    )
    summary = trainer.fit()

    logger.info(f"Best val macro-F1: {summary['best_val_macro_f1']:.4f}")
    if summary["test"] is not None:
        logger.info(
            f"Test  top1={summary['test']['top1']:.4f}  "
            f"macro_f1={summary['test']['macro_f1']:.4f}"
        )
    logger.info(f"Outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
