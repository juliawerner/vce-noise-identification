"""CLI entry point: vce-train [options]"""

import argparse
import logging


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Train a MobileNetV3 noise classifier on the Galar VCE dataset."
    )

    # Experiment
    parser.add_argument("--experiment-id", default="experiment")
    parser.add_argument("--output-dir", default="trained_models")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-val", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--seed", type=int, default=1234)

    # Trainer
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--devices", type=int, nargs="+", default=None)
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument("--precision", type=int, default=32)
    parser.add_argument("--limit-val-batches", type=float, default=1.0)
    parser.add_argument("--limit-test-batches", type=float, default=1.0)
    parser.add_argument("--gradient-clip-val", type=float, default=0.0)
    parser.add_argument("--accumulate-grad-batches", type=int, default=1)
    parser.add_argument("--fast-dev-run", action="store_true")

    # Module
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)

    # Model
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--drop-rate", type=float, default=0.3)
    parser.add_argument("--drop-path-rate", type=float, default=0.2)
    parser.add_argument("--anomaly-weight", type=float, default=1.0,
                        help="Loss weight for the anomaly class (1.0 = no weighting, "
                             "8.8 ≈ inverse class frequency for filtered_train). "
                             "Only used when --loss-function=cross_entropy.")
    parser.add_argument("--loss-function", default="cross_entropy",
                        choices=["cross_entropy", "hu_loss"],
                        help="Training loss. 'hu_loss' is the reference measurement "
                             "pipeline loss (class-balanced Focal + homoscedastic "
                             "uncertainty); 'cross_entropy' is the plain baseline.")
    parser.add_argument("--focal-alpha", type=float, nargs=2, default=None,
                        metavar=("NORMAL", "ANOMALY"),
                        help="Per-class counts for effective-number balancing in the "
                             "Focal loss (default: 559 100).")

    # Optimizer
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-5)

    # Scheduler
    parser.add_argument("--max-lr", type=float, default=None,
                        help="Peak LR for OneCycleLR (default: same as --lr)")
    parser.add_argument("--pct-start", type=float, default=0.3)

    # Dataset
    parser.add_argument("--table", default="metadata")
    parser.add_argument("--measure-mode", default="noise", choices=["noise", "metrics"])
    parser.add_argument("--save-latents", action="store_true",
                        help="In noise mode, also store the 1024-d pre-logits feature "
                             "vector per sample in the _latents table (~14 GB/table over "
                             "the full dataset). Off by default.")
    parser.add_argument("--data-seed", type=int, default=1)
    parser.add_argument("--database-path", default=None)
    parser.add_argument("--data-folder", default=None)
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--database", default="galar")

    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO)
    logging.captureWarnings(True)
    args = _parse_args()

    from ..train import train
    try:
        train(args)
    except Exception as exc:
        logging.exception("Training failed: %s", exc)
        raise


if __name__ == "__main__":
    main()
