from dataclasses import dataclass
from pathlib import Path

import hydra
import mlflow
import numpy as np
import torch
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.conversion_dataset import (
    ConversionDataset,
    collate_conversion,
    mel_to_wav,
    phoneme_pairs,
    sentence_pairs,
)
from src.data.paired_dataset import load_sentence_texts, sentence_text
from src.eval.metrics import GigaAMASR, cer
from src.models.conversion_head import ConversionHead, masked_losses
from src.models.knnvc import load_audio
from src.models.knnvc.knnvc import normalize_rms
from src.train_utils import (
    cer_stats,
    fit,
    log_epoch_artifacts,
    run_experiment,
    save_checkpoint,
    seed_everything,
)
from src.visualizations.viz_utils import save_spectrogram_triplet


@dataclass
class Config:
    """Schema only: values live in conf/train_head.yaml."""

    model: str = MISSING

    pairs_file: str = MISSING
    sentence_texts_file: str = MISSING
    data_root: str = MISSING
    train_speakers: list[int] = MISSING
    val_speakers: list[int] = MISSING
    use_phonemes: bool = MISSING
    phoneme_val_speakers: list[str] = MISSING
    phoneme_post_stages: list[int] = MISSING

    featurizer_model: str = MISSING
    input_layers: list[int] = MISSING
    align_layer: int = MISSING
    n_mels: int = MISSING
    segment_frames: int = MISSING
    augmentations: bool = MISSING
    normalize_loudness: bool = MISSING

    d_model: int = MISSING
    n_conv: int = MISSING
    n_transformer: int = MISSING
    n_heads: int = MISSING
    dropout: float = MISSING
    use_after_mel: bool = MISSING
    residual: bool = MISSING

    lr: float = MISSING
    weight_decay: float = MISSING
    batch_size: int = MISSING
    max_epochs: int = MISSING
    max_patience: int = MISSING
    lambda_delta: float = MISSING
    seed: int = MISSING

    cer_every: int = MISSING
    n_cer_items: int = MISSING
    asr_model: str = MISSING
    griffin_lim_iters: int = MISSING

    out_dir: str = MISSING


cs = ConfigStore.instance()
cs.store(name="head_base_config", node=Config)


def build_datasets(cfg: Config, device):
    common = {
        "data_root": cfg.data_root,
        "featurizer_model": cfg.featurizer_model,
        "input_layers": list(cfg.input_layers),
        "align_layer": cfg.align_layer,
        "n_mels": cfg.n_mels,
        "normalize_loudness": cfg.normalize_loudness,
        "device": device,
    }
    train_pairs = sentence_pairs(cfg.pairs_file, cfg.train_speakers)
    if cfg.use_phonemes:
        train_pairs += phoneme_pairs(
            cfg.data_root, exclude=cfg.phoneme_val_speakers, post_stages=cfg.phoneme_post_stages
        )
    val_sent_pairs = sentence_pairs(cfg.pairs_file, cfg.val_speakers)

    train_ds = ConversionDataset(
        train_pairs,
        split_name="train",
        segment_frames=cfg.segment_frames,
        augmentations=cfg.augmentations,
        **common,
    )
    val_sent_ds = ConversionDataset(val_sent_pairs, split_name="val_sent", **common)
    val_ph_ds = None
    if cfg.use_phonemes:
        val_ph_pairs = phoneme_pairs(
            cfg.data_root, speakers=cfg.phoneme_val_speakers, post_stages=cfg.phoneme_post_stages
        )
        val_ph_ds = ConversionDataset(val_ph_pairs, split_name="val_phon", **common)
    return train_ds, val_sent_ds, val_ph_ds


def run_epoch(model, loader, device, cfg: Config, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals, n = {"l1": 0.0, "delta": 0.0, "loss": 0.0}, 0
    for feats, after, target, mask in tqdm(loader, leave=False, disable=not training):
        feats, after = feats.to(device), after.to(device)
        target, mask = target.to(device), mask.to(device)
        with torch.set_grad_enabled(training), torch.autocast(device.type, dtype=torch.bfloat16):
            pred = model(feats, after, mask)
        losses = masked_losses(pred.float(), target, mask)
        loss = losses["l1"] + cfg.lambda_delta * losses["delta"]
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        totals["l1"] += losses["l1"].item()
        totals["delta"] += losses["delta"].item()
        totals["loss"] += loss.item()
        n += 1
    return {k: v / max(n, 1) for k, v in totals.items()}


class CerProbe:
    """CER on a fixed subset of validation sentences.
    Reference: the GOST sentence text (sentence_texts_file)."""

    def __init__(self, cfg: Config, val_ds: ConversionDataset, device):
        self.cfg = cfg
        self.device = device
        step = max(len(val_ds) // cfg.n_cer_items, 1)
        self.indices = list(range(0, len(val_ds), step))[: cfg.n_cer_items]
        self.ds = val_ds
        self.asr = GigaAMASR(cfg.asr_model, device)
        texts = load_sentence_texts(cfg.sentence_texts_file)
        self.refs = [sentence_text(texts, val_ds.pairs[i]["before"]) for i in self.indices]

    def score(self, wavs: list[torch.Tensor]) -> dict[str, float]:
        hyps = self.asr.transcribe(wavs)
        return cer_stats([cer(r, h) for r, h in zip(self.refs, hyps, strict=True)])

    def baselines(self) -> dict[str, float]:
        root = Path(self.cfg.data_root)
        post = [normalize_rms(load_audio(root / self.ds.pairs[i]["after"])) for i in self.indices]
        warped = [
            mel_to_wav(self.ds.items[i]["target_mel"], self.cfg.n_mels, self.cfg.griffin_lim_iters)
            for i in self.indices
        ]
        out = {}
        for name, wavs in (("post_real", post), ("pre_warped_griffinlim", warped)):
            for stat, v in self.score(wavs).items():
                out[f"val_cer_{stat}_{name}"] = v
        return out

    @torch.no_grad()
    def predict(self, model, i: int) -> torch.Tensor:
        model.eval()
        item = self.ds.items[i]
        feats = item["feats"][None].to(self.device)
        after = item["after_mel"][None].to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            return model(feats, after)[0].float().cpu()

    def evaluate(self, model) -> tuple[dict[str, float], list[torch.Tensor]]:
        preds = [self.predict(model, i) for i in self.indices]
        wavs = [mel_to_wav(p, self.cfg.n_mels, self.cfg.griffin_lim_iters) for p in preds]
        return self.score(wavs), preds


def train(cfg: Config, device):
    seed_everything(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_sent_ds, val_ph_ds = build_datasets(cfg, device)
    print(
        f"Pairs: train={len(train_ds)} val_sent={len(val_sent_ds)} val_phon={len(val_ph_ds or [])}"
    )
    loader_kw = {"batch_size": cfg.batch_size, "collate_fn": collate_conversion, "num_workers": 2}
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kw)
    val_sent_loader = DataLoader(val_sent_ds, shuffle=False, **loader_kw)
    val_ph_loader = DataLoader(val_ph_ds, shuffle=False, **loader_kw) if val_ph_ds else None

    model_kwargs = {
        "n_input_layers": len(cfg.input_layers),
        "n_mels": cfg.n_mels,
        "d_model": cfg.d_model,
        "n_conv": cfg.n_conv,
        "n_transformer": cfg.n_transformer,
        "n_heads": cfg.n_heads,
        "dropout": cfg.dropout,
        "use_after_mel": cfg.use_after_mel,
        "residual": cfg.residual,
    }
    data_cfg = {
        "featurizer_model": cfg.featurizer_model,
        "input_layers": list(cfg.input_layers),
        "align_layer": cfg.align_layer,
        "n_mels": cfg.n_mels,
        "normalize_loudness": cfg.normalize_loudness,
    }
    model = ConversionHead(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ConversionHead: {n_params / 1e6:.2f}M params")
    mlflow.log_param("n_params", n_params)
    mlflow.log_params(
        {
            f"n_train_{k}": sum(p["kind"] == k for p in train_ds.pairs)
            for k in ("sentence", "phoneme")
        }
    )
    mlflow.log_metric(
        "train_mean_dtw_cost", float(np.mean([it["dtw_cost"] for it in train_ds.items]))
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.max_epochs)

    probe = CerProbe(cfg, val_sent_ds, device)
    baselines = probe.baselines()
    mlflow.log_metrics(baselines)
    print("CER baselines:", {k: round(v, 3) for k, v in baselines.items()})

    def save(path: Path, epoch: int, metrics: dict):
        save_checkpoint(path, model, epoch, metrics, model_kwargs=model_kwargs, data_cfg=data_cfg)

    def run_epochs() -> dict[str, float]:
        tr = run_epoch(model, train_loader, device, cfg, optimizer)
        val = run_epoch(model, val_sent_loader, device, cfg)
        metrics = {
            "train_loss": tr["loss"],
            "train_l1": tr["l1"],
            "val_sent_l1": val["l1"],
            "val_sent_delta": val["delta"],
        }
        if val_ph_loader is not None:
            metrics["val_phon_l1"] = run_epoch(model, val_ph_loader, device, cfg)["l1"]
        return metrics

    def evaluate_cer(epoch: int) -> dict[str, float]:
        scores, preds = probe.evaluate(model)
        item = probe.ds.items[probe.indices[0]]
        save_spectrogram_triplet(
            item["after_mel"][None],
            item["target_mel"][None],
            preds[0][None],
            out_dir / f"epoch_{epoch:0{len(str(cfg.max_epochs))}}.png",
            title=f"Epoch {epoch}",
        )
        return scores

    def log_artifacts(tag: str, epoch: int):
        """Spectrograms (after / before warped / prediction) and the predicted wav
        of one validation phrase."""
        i = probe.indices[0]
        item = probe.ds.items[i]
        pred = probe.predict(model, i)
        wav = mel_to_wav(pred, cfg.n_mels, cfg.griffin_lim_iters)
        mels = (item["after_mel"], item["target_mel"], pred)
        log_epoch_artifacts(out_dir, tag, epoch, cfg.max_epochs, mels, wav)

    fit(
        scheduler=scheduler,
        max_epochs=cfg.max_epochs,
        max_patience=cfg.max_patience,
        cer_every=cfg.cer_every,
        run_epochs=run_epochs,
        evaluate_cer=evaluate_cer,
        save=save,
        log_artifacts=log_artifacts,
        ckpt_prefix=out_dir / "best_head",
        stop_metric="val_sent_l1",
    )


@hydra.main(version_base="1.3", config_path="../conf", config_name="train_head")
def main(cfg: Config) -> None:
    run_experiment(cfg, train)


if __name__ == "__main__":
    main()
