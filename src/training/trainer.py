"""Training loop with AMP, mixup, early stopping, checkpoint saving, and W&B logging."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.eval.confusion import plot_confusion_matrix
from src.eval.metrics import build_metrics


class EarlyStopper:
    """Track a monitored metric and signal when training should stop.

    Args:
        patience: Epochs without improvement before stopping.
        mode:     'max' for metrics like F1/accuracy, 'min' for loss.
    """

    def __init__(self, patience: int, mode: str = "max") -> None:
        self.patience = patience
        self.mode = mode
        self.best: float = float("-inf") if mode == "max" else float("inf")
        self.counter: int = 0

    def step(self, value: float) -> bool:
        """Update state. Returns True if training should stop."""
        improved = value > self.best if self.mode == "max" else value < self.best
        if improved:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


class Trainer:
    """Full train/val/test loop for one (backbone, adapter, seed) experiment.

    Args:
        model:        The classifier (backbone + head).
        optimizer:    AdamW or similar; should only cover trainable params.
        scheduler:    LambdaLR stepped once per epoch after validation.
        criterion:    Loss function (CrossEntropyLoss with label smoothing).
        train_loader: Training DataLoader.
        val_loader:   Validation DataLoader.
        cfg:          Hydra OmegaConf DictConfig.
        output_dir:   Root directory for checkpoints, metrics.json, and viz/.
        device:       Training device.
        class_names:  Ordered list of class name strings.
        test_loader:  Optional test DataLoader evaluated once after training.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler,
        criterion: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg,
        output_dir: Path,
        device: torch.device,
        class_names: List[str],
        test_loader: Optional[DataLoader] = None,
    ) -> None:
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.cfg = cfg
        self.output_dir = output_dir
        self.device = device
        self.class_names = class_names

        # AMP only makes sense on CUDA
        self.use_amp: bool = cfg.training.use_amp and device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        # Mixup
        self.use_mixup: bool = getattr(cfg.training, "use_mixup", False)
        self.mixup_alpha: float = float(getattr(cfg.training, "mixup_alpha", 0.4))

        num_classes = len(class_names)
        self.train_metrics = build_metrics(num_classes, device)
        self.val_metrics = build_metrics(num_classes, device)
        self.test_metrics = build_metrics(num_classes, device)

        self.early_stopper = EarlyStopper(patience=cfg.training.early_stop_patience)
        self.best_val_macro_f1: float = -1.0
        self.history: List[Dict] = []

        output_dir.mkdir(parents=True, exist_ok=True)

        self._wandb = None
        if cfg.wandb.enabled:
            self._init_wandb()

    def _init_wandb(self) -> None:
        try:
            import wandb
            from omegaconf import OmegaConf

            mode = "offline" if self.cfg.wandb.offline else "online"
            self._wandb = wandb.init(
                project=self.cfg.wandb.project,
                config=OmegaConf.to_container(self.cfg, resolve=True),
                mode=mode,
                dir=str(self.output_dir),
            )
        except ImportError:
            pass

    def _mixup_batch(
        self, images: torch.Tensor, labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """Return mixed images, label_a, label_b, and lambda."""
        lam = float(np.random.beta(self.mixup_alpha, self.mixup_alpha))
        perm = torch.randperm(images.size(0), device=self.device)
        mixed = lam * images + (1 - lam) * images[perm]
        return mixed, labels, labels[perm], lam

    def _train_epoch(self) -> Dict[str, float]:
        self.model.train()
        self.train_metrics.reset()
        total_loss = 0.0
        n_samples = 0

        for images, labels in tqdm(self.train_loader, desc="train", leave=False):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            batch_size = images.size(0)

            labels_a = labels
            if self.use_mixup:
                images, labels_a, labels_b, lam = self._mixup_batch(images, labels)

            self.optimizer.zero_grad()
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(images)
                if self.use_mixup:
                    loss = (
                        lam * self.criterion(logits, labels_a)
                        + (1 - lam) * self.criterion(logits, labels_b)
                    )
                else:
                    loss = self.criterion(logits, labels)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item() * batch_size
            n_samples += batch_size
            # Update with primary labels (approximate under mixup)
            self.train_metrics.update(logits.detach(), labels_a)

        computed = self.train_metrics.compute()
        return {
            "loss": total_loss / n_samples,
            "top1": float(computed["top1"]),
            "macro_f1": float(computed["macro_f1"]),
        }

    @torch.no_grad()
    def _eval_epoch(
        self,
        loader: DataLoader,
        metrics,
        desc: str,
    ) -> Tuple[Dict, List[int], List[int]]:
        """Evaluate model on a DataLoader.

        Returns:
            Tuple of (stats_dict, all_true_labels, all_predicted_labels).
        """
        self.model.eval()
        metrics.reset()
        total_loss = 0.0
        n_samples = 0
        all_labels: List[int] = []
        all_preds: List[int] = []

        for images, labels in tqdm(loader, desc=desc, leave=False):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            n_samples += images.size(0)
            metrics.update(logits, labels)
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

        computed = metrics.compute()
        stats = {
            "loss": total_loss / n_samples,
            "top1": float(computed["top1"]),
            "macro_f1": float(computed["macro_f1"]),
            "per_class_f1": {
                self.class_names[i]: float(computed["per_class_f1"][i])
                for i in range(len(self.class_names))
            },
        }
        return stats, all_labels, all_preds

    def _save_checkpoint(self, epoch: int, is_best: bool) -> None:
        ckpt = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "best_val_macro_f1": self.best_val_macro_f1,
        }
        last_path = self.output_dir / "last.pt"
        torch.save(ckpt, last_path)
        if is_best:
            shutil.copy(last_path, self.output_dir / "best.pt")

    def fit(self) -> Dict:
        """Run the full training loop, then evaluate on val and test with best weights.

        Returns:
            Summary dict with val/test stats, best_val_macro_f1, and per-epoch history.
            Also saves metrics.json and confusion matrix PNGs to output_dir.
        """
        epochs = self.cfg.training.epochs

        for epoch in range(epochs):
            train_stats = self._train_epoch()
            val_stats, _, _ = self._eval_epoch(self.val_loader, self.val_metrics, "val  ")
            self.scheduler.step()

            val_macro_f1 = val_stats["macro_f1"]
            is_best = val_macro_f1 > self.best_val_macro_f1
            if is_best:
                self.best_val_macro_f1 = val_macro_f1
            self._save_checkpoint(epoch, is_best)

            lr = self.optimizer.param_groups[0]["lr"]
            log = {
                "epoch": epoch + 1,
                "train_loss": round(train_stats["loss"], 6),
                "train_top1": round(train_stats["top1"], 6),
                "train_macro_f1": round(train_stats["macro_f1"], 6),
                "val_loss": round(val_stats["loss"], 6),
                "val_top1": round(val_stats["top1"], 6),
                "val_macro_f1": round(val_macro_f1, 6),
                "lr": lr,
            }
            self.history.append(log)

            print(
                f"Epoch {epoch+1:3d}/{epochs} | "
                f"train_loss={log['train_loss']:.4f} | "
                f"val_top1={log['val_top1']:.4f} | "
                f"val_macro_f1={log['val_macro_f1']:.4f}"
                + (" *" if is_best else "")
            )

            if self._wandb is not None:
                self._wandb.log(
                    {f"train/{k}": v for k, v in train_stats.items()}
                    | {f"val/{k}": v for k, v in val_stats.items() if k != "per_class_f1"}
                    | {"lr": lr, "epoch": epoch + 1}
                )

            if self.early_stopper.step(val_macro_f1):
                print(f"Early stopping triggered at epoch {epoch + 1}.")
                break

        # ── Final evaluation with best checkpoint ────────────────────────────
        best_ckpt_path = self.output_dir / "best.pt"
        if best_ckpt_path.exists():
            best_ckpt = torch.load(best_ckpt_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(best_ckpt["model_state"])
            print("Loaded best checkpoint for final evaluation.")

        viz_dir = self.output_dir / "viz"
        val_stats_final, val_labels, val_preds = self._eval_epoch(
            self.val_loader, self.val_metrics, "val* "
        )
        plot_confusion_matrix(
            val_labels, val_preds, self.class_names,
            viz_dir / "confusion_val.png",
            title="Validation Confusion Matrix (best ckpt)",
        )

        test_stats_final = None
        if self.test_loader is not None:
            test_stats_final, test_labels, test_preds = self._eval_epoch(
                self.test_loader, self.test_metrics, "test "
            )
            plot_confusion_matrix(
                test_labels, test_preds, self.class_names,
                viz_dir / "confusion_test.png",
                title="Test Confusion Matrix (best ckpt)",
            )
            print(
                f"Test  | top1={test_stats_final['top1']:.4f} | "
                f"macro_f1={test_stats_final['macro_f1']:.4f}"
            )

        summary = {
            "best_val_macro_f1": self.best_val_macro_f1,
            "val": val_stats_final,
            "test": test_stats_final,
            "history": self.history,
        }
        with open(self.output_dir / "metrics.json", "w") as f:
            json.dump(summary, f, indent=2)

        if self._wandb is not None:
            if test_stats_final is not None:
                self._wandb.log({f"test/{k}": v for k, v in test_stats_final.items()
                                 if k != "per_class_f1"})
            self._wandb.finish()

        return summary
