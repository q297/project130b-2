"""
CER of records before operation (units -> decoder -> Griffin-Lim) must be near to
CER Griffin-Lim from real LogMel. Otherwise, units or decoders lose intelligibility and training the model
after->units is meaningless.
"""

from dataclasses import dataclass
from pathlib import Path

import hydra
import mlflow
import torch
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.conversion_dataset import mel_to_wav, phoneme_pairs, sentence_pairs
from src.data.paired_dataset import load_sentence_texts, sentence_text
from src.data.units import (
    UnitDecoderDataset,
    before_recordings,
    collate_units,
    extract_recordings,
    fit_kmeans,
    unit_perplexity,
)
from src.eval.metrics import GigaAMASR, cer
from src.models.conversion_head import masked_losses
from src.models.knnvc import load_audio
from src.models.knnvc.knnvc import normalize_rms
from src.models.unit_models import UnitDecoder
from src.train_utils import (
    cer_stats,
    fit,
    log_epoch_artifacts,
    run_experiment,
    save_checkpoint,
    seed_everything,
)


@dataclass
class Config:
    """Schema only: values live in conf/train_unit_decoder.yaml."""

    model: str = MISSING

    pairs_file: str = MISSING
    sentence_texts_file: str = MISSING
    data_root: str = MISSING
    train_speakers: list[int] = MISSING
    val_speakers: list[int] = MISSING
    use_phonemes: bool = MISSING
    phoneme_val_speakers: list[str] = MISSING

    featurizer_model: str = MISSING
    unit_layer: int = MISSING
    sv_model: str = MISSING
    n_mels: int = MISSING
    normalize_loudness: bool = MISSING
    segment_frames: int = MISSING
    unit_noise: float = MISSING

    n_units: int = MISSING
    kmeans_seed: int = MISSING

    d_model: int = MISSING
    n_conv: int = MISSING
    n_transformer: int = MISSING
    n_heads: int = MISSING
    dropout: float = MISSING

    lr: float = MISSING
    weight_decay: float = MISSING
    batch_size: int = MISSING
    max_epochs: int = MISSING
    max_patience: int = MISSING
    lambda_delta: float = MISSING
    seed: int = MISSING

    cer_every: int = MISSING
    asr_model: str = MISSING
    griffin_lim_iters: int = MISSING

    out_dir: str = MISSING


cs = ConfigStore.instance()
cs.store(name="unit_decoder_base_config", node=Config)


def build_items(cfg: Config, device):
    common = {
        "data_root": cfg.data_root,
        "featurizer_model": cfg.featurizer_model,
        "unit_layer": cfg.unit_layer,
        "sv_model": cfg.sv_model,
        "n_mels": cfg.n_mels,
        "normalize_loudness": cfg.normalize_loudness,
        "device": device,
    }
    train_pairs = sentence_pairs(cfg.pairs_file, cfg.train_speakers)
    if cfg.use_phonemes:
        train_pairs += phoneme_pairs(cfg.data_root, exclude=cfg.phoneme_val_speakers)
    train = extract_recordings(before_recordings(train_pairs), split_name="dec_train", **common)
    val_sent = extract_recordings(
        before_recordings(sentence_pairs(cfg.pairs_file, cfg.val_speakers)),
        split_name="dec_val_sent",
        **common,
    )
    val_ph = []
    if cfg.use_phonemes:
        val_ph = extract_recordings(
            before_recordings(phoneme_pairs(cfg.data_root, speakers=cfg.phoneme_val_speakers)),
            split_name="dec_val_phon",
            **common,
        )
    return train, val_sent, val_ph


def run_epoch(model, loader, device, cfg: Config, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals, n = {"l1": 0.0, "delta": 0.0, "loss": 0.0}, 0
    for units, mel, mask, spk in tqdm(loader, leave=False, disable=not training):
        units, mel, mask, spk = units.to(device), mel.to(device), mask.to(device), spk.to(device)
        with torch.set_grad_enabled(training), torch.autocast(device.type, dtype=torch.bfloat16):
            pred = model(units, spk, mel.shape[-1], mask)
        losses = masked_losses(pred.float(), mel, mask)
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


class ResynthCerProbe:
    def __init__(self, cfg: Config, ds: UnitDecoderDataset, device):
        self.cfg, self.ds, self.device = cfg, ds, device
        self.asr = GigaAMASR(cfg.asr_model, device)
        root = Path(cfg.data_root)
        self.originals = [normalize_rms(load_audio(root / it["path"])) for it in ds.items]
        texts = load_sentence_texts(cfg.sentence_texts_file)
        self.refs = [sentence_text(texts, it["path"]) for it in ds.items]

    def score(self, wavs: list[torch.Tensor]) -> dict[str, float]:
        hyps = self.asr.transcribe(wavs)
        return cer_stats([cer(r, h) for r, h in zip(self.refs, hyps, strict=True)])

    def baselines(self) -> dict[str, float]:
        gl = [
            mel_to_wav(it["mel"], self.cfg.n_mels, self.cfg.griffin_lim_iters)
            for it in self.ds.items
        ]
        out = {}
        for name, wavs in (("pre_real", self.originals), ("pre_griffinlim", gl)):
            for stat, v in self.score(wavs).items():
                out[f"val_cer_{stat}_{name}"] = v
        return out

    @torch.no_grad()
    def predict(self, model, i: int) -> torch.Tensor:
        model.eval()
        units = self.ds.units[i][None].to(self.device)
        spk = self.ds.spk[i][None].to(self.device)
        n_frames = self.ds.items[i]["mel"].shape[-1]
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            return model(units, spk, n_frames)[0].float().cpu()

    def evaluate(self, model) -> tuple[dict[str, float], list[torch.Tensor]]:
        preds = [self.predict(model, i) for i in range(len(self.ds))]
        wavs = [mel_to_wav(p, self.cfg.n_mels, self.cfg.griffin_lim_iters) for p in preds]
        return self.score(wavs), preds


def train(cfg: Config, device):
    seed_everything(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_items, val_sent_items, val_ph_items = build_items(cfg, device)
    centroids = fit_kmeans(
        torch.cat([it["feats"] for it in train_items]), cfg.n_units, cfg.kmeans_seed
    )

    train_ds = UnitDecoderDataset(train_items, centroids, cfg.segment_frames, cfg.unit_noise)
    val_sent_ds = UnitDecoderDataset(val_sent_items, centroids)
    val_ph_ds = UnitDecoderDataset(val_ph_items, centroids) if val_ph_items else None

    minutes = sum(it["mel"].shape[-1] for it in train_items) / 100 / 60
    stats = {
        "train_minutes": minutes,
        "unit_perplexity_train": unit_perplexity(torch.cat(train_ds.units), cfg.n_units),
        "unit_perplexity_val_sent": unit_perplexity(torch.cat(val_sent_ds.units), cfg.n_units),
    }
    mlflow.log_params(
        {"n_train_recordings": len(train_items), "n_val_sent_recordings": len(val_sent_items)}
    )
    mlflow.log_metrics(stats)
    print(
        f"Recordings: train={len(train_items)} ({minutes:.1f} min) val_sent={len(val_sent_items)} "
        f"val_phon={len(val_ph_items)} | " + " ".join(f"{k}={v:.1f}" for k, v in stats.items())
    )

    loader_kw = {"batch_size": cfg.batch_size, "collate_fn": collate_units, "num_workers": 2}
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kw)
    val_sent_loader = DataLoader(val_sent_ds, shuffle=False, **loader_kw)
    val_ph_loader = DataLoader(val_ph_ds, shuffle=False, **loader_kw) if val_ph_ds else None

    model_kwargs = {
        "n_units": cfg.n_units,
        "n_mels": cfg.n_mels,
        "d_model": cfg.d_model,
        "n_conv": cfg.n_conv,
        "n_transformer": cfg.n_transformer,
        "n_heads": cfg.n_heads,
        "dropout": cfg.dropout,
    }
    data_cfg = {
        "featurizer_model": cfg.featurizer_model,
        "unit_layer": cfg.unit_layer,
        "sv_model": cfg.sv_model,
        "n_mels": cfg.n_mels,
        "normalize_loudness": cfg.normalize_loudness,
    }
    model = UnitDecoder(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"UnitDecoder: {n_params / 1e6:.2f}M params")
    mlflow.log_param("n_params", n_params)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.max_epochs)

    probe = ResynthCerProbe(cfg, val_sent_ds, device)
    baselines = probe.baselines()
    mlflow.log_metrics(baselines)
    print("CER baselines:", {k: round(v, 3) for k, v in baselines.items()})

    def save(path: Path, epoch: int, metrics: dict):
        save_checkpoint(
            path,
            model,
            epoch,
            metrics,
            model_kwargs=model_kwargs,
            data_cfg=data_cfg,
            centroids=centroids,
        )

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

    def log_artifacts(tag: str, epoch: int):
        item = probe.ds.items[0]
        pred = probe.predict(model, 0)
        wav = mel_to_wav(pred, cfg.n_mels, cfg.griffin_lim_iters)
        names = ("До операции", "До операции", "Ресинтез из единиц")
        mels = (item["mel"], item["mel"], pred)
        log_epoch_artifacts(out_dir, tag, epoch, cfg.max_epochs, mels, wav, names)

    fit(
        scheduler=scheduler,
        max_epochs=cfg.max_epochs,
        max_patience=cfg.max_patience,
        cer_every=cfg.cer_every,
        run_epochs=run_epochs,
        evaluate_cer=lambda epoch: probe.evaluate(model)[0],
        save=save,
        log_artifacts=log_artifacts,
        ckpt_prefix=out_dir / "best_unit_decoder",
        stop_metric="val_sent_l1",
    )


@hydra.main(version_base="1.3", config_path="../conf", config_name="train_unit_decoder")
def main(cfg: Config) -> None:
    run_experiment(cfg, train)


if __name__ == "__main__":
    main()
