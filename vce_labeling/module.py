"""PyTorch Lightning training module for VCE image classification."""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.utils.data as data
from pytorch_lightning import LightningModule
from torchmetrics import (
    Accuracy,
    F1Score,
    MetricCollection,
    Precision,
    Recall,
)

from .collate import vision_collate_fn
from .dataset import GalarDataset
from .loss import FocalLoss, HULoss
from .model import MobileNetV3Small
from .noise_features import create_run_table, save_epoch_noise_features, save_latent_vectors

logger = logging.getLogger(__name__)


class _NoiseAccumulator:
    """Accumulates per-sample noise features across batches within one epoch."""

    def __init__(self):
        self.max_confs: torch.Tensor = torch.tensor([])
        self.entropies: torch.Tensor = torch.tensor([])
        self.losses: torch.Tensor = torch.tensor([])
        self.samples_learned: List[np.ndarray] = []
        self.filenames: List[np.ndarray] = []

    def update(self, logits: torch.Tensor, labels: torch.Tensor, filenames,
               per_loss: Optional[torch.Tensor] = None):
        with torch.no_grad():
            if per_loss is None:
                per_loss = F.cross_entropy(logits, labels, reduction="none")
            per_loss = per_loss.detach().cpu()
            probs = F.softmax(logits, dim=1)
            max_conf, preds = probs.max(dim=1)
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1)
            learned = (preds == labels).cpu().numpy()

        self.losses = torch.cat([self.losses, per_loss])
        self.max_confs = torch.cat([self.max_confs, max_conf.detach().cpu()])
        self.entropies = torch.cat([self.entropies, entropy.detach().cpu()])
        self.samples_learned.append(learned)
        if filenames is not None:
            self.filenames.append(np.array(filenames))

    def is_ready(self) -> bool:
        return bool(self.samples_learned) and bool(self.filenames)

    def to_numpy(self):
        return (
            self.max_confs.numpy(),
            self.entropies.numpy(),
            self.losses.numpy(),
            np.concatenate(self.samples_learned),
            np.concatenate(self.filenames),
        )


class VCEModule(LightningModule):
    """Training module for binary VCE anomaly classification.

    Supports two dataset modes controlled by ``measure_mode``:
    - ``noise``: trains on all data and records per-sample noise features per epoch
      into a DuckDB table for subsequent mislabel detection (see arXiv:2602.06938).
    - ``metrics``: standard train/val/test split with full metric reporting.
    """

    def __init__(
        self,
        database_path: Optional[str] = None,
        data_folder: Optional[str] = None,
        resolution: int = 224,
        dataset_seed: int = 1,
        table: str = "metadata",
        measure_mode: str = "noise",
        database: str = "galar",
        pretrained: bool = True,
        drop_rate: float = 0.3,
        drop_path_rate: float = 0.2,
        anomaly_weight: float = 1.0,
        loss_function: str = "cross_entropy",
        focal_alpha: Optional[List[float]] = None,
        lr: float = 0.001,
        weight_decay: float = 1e-5,
        max_lr: Optional[float] = None,
        pct_start: float = 0.3,
        batch_size: int = 64,
        num_workers: int = 0,
        experiment_id: str = "experiment",
        save_latents: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.train_set = None
        self.val_set = None
        self.test_set = None
        self._initialized = False
        self._noise_acc: Optional[_NoiseAccumulator] = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self, stage: str) -> None:
        if self._initialized:
            return
        self._initialized = True

        hp = self.hparams
        self.train_set, self.val_set, self.test_set = GalarDataset.splits(
            database_path=hp.database_path,
            data_folder=hp.data_folder,
            resolution=(hp.resolution, hp.resolution),
            measure_mode=hp.measure_mode,
            table=hp.table,
        )

        num_classes = len(self.train_set.class_names)

        self.model = MobileNetV3Small(
            labels=num_classes,
            pretrained=hp.pretrained,
            drop_rate=hp.drop_rate,
            drop_path_rate=hp.drop_path_rate,
        )

        # Loss: "hu_loss" is the reference measurement-pipeline loss (class-balanced Focal wrapped in single-task homoscedastic-uncertainty weighting); "cross_entropy" is the plain baseline.
        self.focal = None
        self.hu = None
        if hp.loss_function == "hu_loss":
            # class order is [normal, anomaly]; default counts were [559, 100]
            alpha = list(hp.focal_alpha) if hp.focal_alpha else [559.0, 100.0]
            self.focal = FocalLoss(alpha=alpha, gamma=2.0)
            self.hu = HULoss(task_num=1)
            self.criterion = None
        elif hp.anomaly_weight != 1.0:
            # class order is [normal, anomaly]
            weights = torch.tensor([1.0, hp.anomaly_weight], dtype=torch.float32)
            self.criterion = torch.nn.CrossEntropyLoss(weight=weights)
        else:
            self.criterion = torch.nn.CrossEntropyLoss()

        def _make_metrics(prefix: str) -> MetricCollection:
            return MetricCollection({
                f"{prefix}_accuracy": Accuracy("multiclass", num_classes=num_classes),
                f"{prefix}_precision": Precision("multiclass", num_classes=num_classes, average="macro"),
                f"{prefix}_recall": Recall("multiclass", num_classes=num_classes, average="macro"),
                f"{prefix}_f1": F1Score("multiclass", num_classes=num_classes, average="macro"),
            })

        self.train_metrics = _make_metrics("train")
        self.val_metrics = _make_metrics("val")
        self.test_metrics = _make_metrics("test")

        logger.info("Train set: %d  Val set: %d  Test set: %d",
                    len(self.train_set), len(self.val_set), len(self.test_set))

    # ------------------------------------------------------------------
    # Optimizer / scheduler
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        hp = self.hparams
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=hp.lr,
            weight_decay=hp.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        max_lr = hp.max_lr if hp.max_lr is not None else hp.lr
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            total_steps=self.trainer.estimated_stepping_batches,
            pct_start=hp.pct_start,
            anneal_strategy="cos",
            cycle_momentum=True,
            base_momentum=0.85,
            max_momentum=0.95,
            div_factor=25.0,
            final_div_factor=10000.0,
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    # ------------------------------------------------------------------
    # Dataloaders
    # ------------------------------------------------------------------

    def _make_loader(self, dataset, shuffle: bool = False) -> data.DataLoader:
        hp = self.hparams
        sampler = None
        if shuffle:
            g = torch.Generator()
            g.manual_seed(hp.dataset_seed)
            sampler = data.RandomSampler(dataset, generator=g)

        return data.DataLoader(
            dataset,
            batch_size=hp.batch_size,
            sampler=sampler,
            num_workers=hp.num_workers,
            collate_fn=vision_collate_fn,
            multiprocessing_context="fork" if hp.num_workers > 0 else None,
            persistent_workers=hp.num_workers > 0,
            prefetch_factor=2 if hp.num_workers > 0 else None,
            pin_memory=True,
        )

    def train_dataloader(self):
        return self._make_loader(self.train_set, shuffle=True)

    def val_dataloader(self):
        return self._make_loader(self.val_set)

    def test_dataloader(self):
        return self._make_loader(self.test_set)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def on_train_start(self) -> None:
        hp = self.hparams
        if hp.measure_mode == "noise":
            create_run_table(hp.database, hp.experiment_id, hp.dataset_seed, hp.measure_mode)

    def on_train_end(self) -> None:
        hp = self.hparams
        if hp.measure_mode != "noise":
            return
        if self.trainer.global_rank != 0:
            return
        if self.trainer.world_size > 1:
            logger.warning(
                "Latent saving in multi-GPU noise mode captures rank-0 samples only. "
                "Run noise measurement on a single GPU for complete latent tables."
            )
        table_name = f"{hp.experiment_id}_{hp.dataset_seed}_latents"
        loader = self._make_loader(self.train_set, shuffle=False)
        save_latent_vectors(self.model, loader, table_name, hp.database, self.device,
                            save_latents=hp.save_latents)

    def on_train_epoch_start(self) -> None:
        self._noise_acc = _NoiseAccumulator()

    def _compute_loss(self, logits: torch.Tensor, labels: torch.Tensor):
        """Return (mean_loss, per_sample_loss) for the configured loss."""
        if self.hu is not None:
            focal_mean, per_sample = self.focal(logits, labels)
            mean_loss = self.hu([focal_mean])
            return mean_loss, per_sample
        per_sample = F.cross_entropy(logits, labels, reduction="none")
        if self.criterion.weight is not None:
            # match the weighted reduction torch uses (sum w_i l_i / sum w_i)
            mean_loss = self.criterion(logits, labels)
        else:
            mean_loss = per_sample.mean()
        return mean_loss, per_sample

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        data_x = batch["data"]
        labels = batch["labels"]
        metadata = batch.get("metadata", {})

        logits = self.model(data_x)
        loss, per_sample = self._compute_loss(logits, labels)

        if self.hparams.measure_mode == "noise":
            filenames = metadata.get("filename", None)
            self._noise_acc.update(logits, labels, filenames, per_sample)

        with torch.no_grad():
            preds = logits.argmax(dim=1)
            self.train_metrics(preds, labels)

        self.log("train_loss", loss, on_step=False, on_epoch=True, batch_size=len(labels), prog_bar=True)

        if self.current_epoch == self.trainer.max_epochs - 1:
            self._append_predictions_csv("train", preds, labels, metadata)

        return loss

    def on_train_epoch_end(self) -> None:
        self.log_dict(self.train_metrics.compute(), on_epoch=True)
        self.train_metrics.reset()

        hp = self.hparams
        if hp.measure_mode == "noise" and self._noise_acc is not None and self._noise_acc.is_ready():
            max_confs, entropies, losses, samples_learned, filenames = self._noise_acc.to_numpy()
            save_epoch_noise_features(
                max_confs, entropies, losses, samples_learned, filenames,
                epoch_num=self.current_epoch,
                database=hp.database,
                run_id=hp.experiment_id,
                run_seed=hp.dataset_seed,
            )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validation_step(self, batch: dict, batch_idx: int):
        data_x = batch["data"]
        labels = batch["labels"]
        metadata = batch.get("metadata", {})

        logits = self.model(data_x)
        loss, _ = self._compute_loss(logits, labels)

        preds = logits.argmax(dim=1)
        self.val_metrics(preds, labels)
        self.log("val_loss", loss, on_step=False, on_epoch=True, batch_size=len(labels))

        if self.current_epoch == self.trainer.max_epochs - 1:
            self._append_predictions_csv("val", preds, labels, metadata)

    def on_validation_epoch_end(self) -> None:
        self.log_dict(self.val_metrics.compute(), on_epoch=True)
        self.val_metrics.reset()

    # ------------------------------------------------------------------
    # Test
    # ------------------------------------------------------------------

    def test_step(self, batch: dict, batch_idx: int):
        data_x = batch["data"]
        labels = batch["labels"]
        metadata = batch.get("metadata", {})

        logits = self.model(data_x)
        loss, _ = self._compute_loss(logits, labels)

        preds = logits.argmax(dim=1)
        self.test_metrics(preds, labels)
        self.log("test_loss", loss, on_step=False, on_epoch=True, batch_size=len(labels))

        self._append_predictions_csv("test", preds, labels, metadata)

    def on_test_epoch_end(self) -> None:
        self.log_dict(self.test_metrics.compute(), on_epoch=True)
        self.test_metrics.reset()

    # ------------------------------------------------------------------
    # Checkpoint / load
    # ------------------------------------------------------------------

    def on_load_checkpoint(self, checkpoint) -> None:
        self.setup("train")
        for k, v in self.state_dict().items():
            if k not in checkpoint["state_dict"]:
                logger.warning("%s not in checkpoint, using init value", k)
                checkpoint["state_dict"][k] = v

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _append_predictions_csv(self, split: str, preds: torch.Tensor,
                                  labels: torch.Tensor, metadata: dict) -> None:
        row = metadata.copy() if metadata else {}
        row["preds_cnn"] = preds.cpu().numpy()
        row["labels"] = labels.cpu().numpy()
        df = pd.DataFrame(row)
        run_dir = Path(os.getcwd())
        path = run_dir.parent / (run_dir.name + f"_cnn_{split}_output")
        df.to_csv(path, mode="a", index=False, header=not path.exists())
