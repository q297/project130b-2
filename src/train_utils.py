"""Shared pieces of the training scripts (train_head, train_unit_head, train_unit_decoder):
seeding, Hydra/MLflow entry point, CER scoring, checkpoints, epoch artifacts and the
epoch loop with CER checkpoints and early stopping."""

import random
import signal
from collections.abc import Callable
from pathlib import Path

import mlflow
import numpy as np
import torch
from omegaconf import OmegaConf
from torchcodec.encoders import AudioEncoder

from src.visualizations.viz_utils import save_spectrogram_triplet

mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _raise_keyboard_interrupt(signum, frame):
    raise KeyboardInterrupt


def run_experiment(cfg, train: Callable) -> None:
    """Entry point body shared by the training scripts: device, MLflow run, train(cfg, device)."""
    # pkill/kill sends SIGTERM: turn it into an exception so that `finally` runs
    # (last-epoch artifacts) and MLflow closes the run
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    with mlflow.start_run(run_name=cfg.model):
        mlflow.log_params(OmegaConf.to_container(cfg, resolve=True))
        train(cfg, device)


def cer_stats(errors) -> dict[str, float]:
    """Median and mean CER (mean of CER clipped to 1, so one hallucination can't dominate)."""
    errors = np.asarray(errors)
    return {"median": float(np.median(errors)), "mean": float(np.clip(errors, 0, 1).mean())}


def save_checkpoint(path: Path, model: torch.nn.Module, epoch: int, metrics: dict, **extra):
    torch.save({"model": model.state_dict(), **extra, "epoch": epoch, "metrics": metrics}, path)


def log_epoch_artifacts(
    out_dir: Path,
    tag: str,
    epoch: int,
    max_epochs: int,
    mels: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    wav: torch.Tensor,
    names: tuple[str, str, str] | None = None,
):
    """PNG of three spectrograms and the predicted wav -> MLflow epochs/<tag>/."""
    stem = out_dir / f"{tag}_epoch_{epoch:0{len(str(max_epochs))}}"
    save_spectrogram_triplet(
        *(m[None] for m in mels),
        stem.with_suffix(".png"),
        title=f"{tag} epoch {epoch}",
        **({"names": names} if names else {}),
    )
    AudioEncoder(wav[None], sample_rate=16000).to_file(str(stem.with_suffix(".wav")))
    for suffix in (".png", ".wav"):
        mlflow.log_artifact(str(stem.with_suffix(suffix)), artifact_path=f"epochs/{tag}")


def fit(
    *,
    scheduler,
    max_epochs: int,
    max_patience: int,
    cer_every: int,
    run_epochs: Callable[[], dict[str, float]],
    evaluate_cer: Callable[[int], dict[str, float]],
    save: Callable[[Path, int, dict], None],
    log_artifacts: Callable[[str, int], None],
    ckpt_prefix: Path,
    stop_metric: str,
    maximize: bool = False,
) -> None:
    """Epoch loop shared by the training scripts.

    run_epochs() trains one epoch and validates, returning the epoch metrics;
    evaluate_cer(epoch) returns {"median", "mean"} CER every `cer_every` epochs (and on epoch 1).
    Saves <ckpt_prefix>_cer.pt on the best mean CER and <ckpt_prefix>_<name>.pt on the best
    `stop_metric` (name = stop_metric without the "val_sent_" prefix), which also drives
    early stopping. log_artifacts(tag, epoch) runs after the first and the last epoch.
    """
    stop_name = stop_metric.removeprefix("val_sent_")
    cer_path = Path(f"{ckpt_prefix}_cer.pt")
    stop_path = Path(f"{ckpt_prefix}_{stop_name}.pt")
    width = len(str(max_epochs))
    best_stop = -float("inf") if maximize else float("inf")
    best_cer, patience, last_epoch = float("inf"), 0, 0
    try:
        for epoch in range(1, max_epochs + 1):
            metrics = run_epochs()
            scheduler.step()
            metrics["lr"] = scheduler.get_last_lr()[0]

            if epoch % cer_every == 0 or epoch == 1:
                scores = evaluate_cer(epoch)
                metrics["val_cer_median"], metrics["val_cer_mean"] = (
                    scores["median"],
                    scores["mean"],
                )
                if scores["mean"] < best_cer:
                    best_cer = scores["mean"]
                    save(cer_path, epoch, metrics)

            mlflow.log_metrics(metrics, step=epoch)
            print(
                f"[Epoch {epoch:>{width}}/{max_epochs}] "
                + " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            )
            last_epoch = epoch
            if epoch == 1:
                log_artifacts("first", epoch)

            value = metrics[stop_metric]
            if value > best_stop if maximize else value < best_stop:
                best_stop, patience = value, 0
                save(stop_path, epoch, metrics)
            else:
                patience += 1
                if patience >= max_patience:
                    print(f"Early stopping at epoch {epoch} | best {stop_metric}={best_stop:.4f}")
                    break
    finally:
        # last completed epoch: end, early stopping, error or stop via SIGTERM
        if last_epoch > 0:
            log_artifacts("last", last_epoch)

    mlflow.log_metrics({f"best_{stop_metric}": best_stop, "best_val_cer_mean": best_cer})
    for path in (stop_path, cer_path):
        print(f"Checkpoint: {path}")
