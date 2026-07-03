"""Core training function called by the CLI entry point."""

import datetime
import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Mapping, Sequence

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import tabulate
import torch
from lightning.fabric.utilities.seed import reset_seed, seed_everything
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.utilities.rank_zero import rank_zero_only

from .module import VCEModule

matplotlib.use("Agg")
msglogger = logging.getLogger(__name__)


def _git_version() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except subprocess.CalledProcessError:
        return "unknown"


@rank_zero_only
def _clear_outputs() -> None:
    for item in Path(".").iterdir():
        if item.name in ("checkpoints", "logs"):
            shutil.rmtree(item)


@rank_zero_only
def _plot_metrics(experiment_id: str) -> None:
    csv_path = Path("logs") / "metrics.csv"
    if not csv_path.exists():
        return

    df = pd.read_csv(csv_path)
    if "epoch" not in df.columns:
        return

    epoch_df = df.groupby("epoch").last().reset_index()

    fig, ax = plt.subplots(figsize=(10, 5))

    if "train_loss" in epoch_df.columns:
        train = epoch_df[["epoch", "train_loss"]].dropna()
        ax.plot(train["epoch"], train["train_loss"], marker="o", label="train loss")

    if "val_loss" in epoch_df.columns:
        val = epoch_df[["epoch", "val_loss"]].dropna()
        if not val.empty:
            ax.plot(val["epoch"], val["val_loss"], marker="o", label="val loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(experiment_id)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("loss_curves.png", dpi=150)
    plt.close(fig)
    msglogger.info("Loss curves saved to loss_curves.png")


def train(args) -> None:
    torch.set_float32_matmul_precision("high")
    seed_everything(args.seed, workers=True)

    run_dir = Path(args.output_dir).resolve() / args.experiment_id / "mobilenet_v3_small"
    run_dir.mkdir(parents=True, exist_ok=True)
    original_cwd = Path.cwd()
    # Resolve database path before chdir so noise features land in the repo-root galar.db
    args.database = str(Path(args.database + ".db").resolve().with_suffix(""))
    os.chdir(run_dir)

    if not args.fast_dev_run and not args.resume:
        _clear_outputs()

    module = VCEModule(
        database_path=args.database_path,
        data_folder=args.data_folder,
        resolution=args.resolution,
        dataset_seed=args.data_seed,
        table=args.table,
        measure_mode=args.measure_mode,
        database=args.database,
        pretrained=args.pretrained,
        drop_rate=args.drop_rate,
        drop_path_rate=args.drop_path_rate,
        anomaly_weight=args.anomaly_weight,
        loss_function=args.loss_function,
        focal_alpha=args.focal_alpha,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_lr=args.max_lr,
        pct_start=args.pct_start,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        experiment_id=args.experiment_id,
        save_latents=args.save_latents,
    )

    checkpoint_cb = ModelCheckpoint(
        dirpath="checkpoints",
        save_top_k=-1,
        save_last=True,
        verbose=True,
        every_n_epochs=1,
    )
    callbacks = [LearningRateMonitor(), checkpoint_cb]

    trainer = Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        max_epochs=args.max_epochs,
        limit_val_batches=args.limit_val_batches,
        limit_test_batches=args.limit_test_batches,
        gradient_clip_val=args.gradient_clip_val,
        accumulate_grad_batches=args.accumulate_grad_batches,
        fast_dev_run=args.fast_dev_run,
        precision=args.precision,
        callbacks=callbacks,
        logger=CSVLogger(".", version="logs", name=""),
        default_root_dir=".",
        deterministic="warn",
        benchmark=False,
        enable_model_summary=False,
    )

    ckpt_path = None
    if args.resume:
        last = Path("checkpoints") / "last.ckpt"
        if last.exists():
            msglogger.info("Resuming from %s", last)
            ckpt_path = str(last)

    msglogger.info("Starting training (seed=%s)", args.seed)
    trainer.fit(module, ckpt_path=ckpt_path)

    _plot_metrics(args.experiment_id)

    val_outputs: List[Dict] = []
    test_outputs: List[Dict] = []

    # In metrics mode the val and test sets are the same object, so a separate
    # validate() pass just duplicates the test metrics — skip it.
    skip_val = args.skip_val or args.measure_mode == "metrics"

    if not trainer.fast_dev_run:
        reset_seed()
        if not skip_val:
            trainer.validate(ckpt_path=None)
            if trainer.logged_metrics:
                val_outputs.append(dict(trainer.logged_metrics))

        if not args.skip_test:
            reset_seed()
            trainer.test(ckpt_path=None)
            if trainer.logged_metrics:
                test_outputs.append(dict(trainer.logged_metrics))

    history_path = original_cwd / args.output_dir / "history.jsonl"
    history_path.parent.mkdir(parents=True, exist_ok=True)

    @rank_zero_only
    def _summarize(stage: str, outputs: Sequence[Mapping[str, float]]) -> None:
        if not outputs:
            return
        df = pd.DataFrame.from_dict(outputs).astype(float)
        if df.empty:
            return
        df.to_json(f"{stage}_results.json")
        df.to_pickle(f"{stage}_results.pkl")
        table_str = tabulate.tabulate(
            df.mean().items(),
            headers=["Metric", "Value"],
            tablefmt="github",
        )
        msglogger.info("Averaged %s metrics:\n%s", stage, table_str)

        with open("results.log", "a") as lf:
            lf.write(f"\n[{datetime.datetime.now().isoformat()}] {stage}\n")
            lf.write(table_str + "\n")

        with history_path.open("a+") as fp:
            for out in outputs:
                record = dict(out)
                record.update({
                    "stage": stage,
                    "experiment": args.experiment_id,
                    "model": "mobilenet_v3_small",
                    "date": datetime.datetime.now().isoformat(),
                    "seed": args.seed,
                    "version": _git_version(),
                })
                for k, v in record.items():
                    if isinstance(v, torch.Tensor):
                        record[k] = v.item() if v.numel() == 1 else v.cpu().tolist()
                fp.write(json.dumps(record) + "\n")

    _summarize("val", val_outputs)
    _summarize("test", test_outputs)
