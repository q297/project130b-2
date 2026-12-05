from dataclasses import dataclass
from pathlib import Path

import hydra
import mlflow
import numpy as np
import torch
import torch.nn.functional as F
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.conversion_dataset import mel_to_wav, phoneme_pairs, sentence_pairs
from src.data.paired_dataset import load_sentence_texts, sentence_text
from src.data.unit_pairs import UnitPairDataset, collate_unit_pairs
from src.data.units import speaker_vectors
from src.eval.metrics import GigaAMASR, SpeakerEmbedder, cer
from src.models.knnvc import load_audio
from src.models.knnvc.knnvc import normalize_rms
from src.models.unit_models import UnitDecoder, UnitHead
from src.train_utils import (
    cer_stats,
    fit,
    log_epoch_artifacts,
    run_experiment,
    save_checkpoint,
    seed_everything,
)
from src.utils import compute_logmel


@dataclass
class Config:
    """Schema only: values live in conf/train_unit_head.yaml."""

    model: str = MISSING
    unit_decoder_ckpt: str = MISSING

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
    segment_frames: int = MISSING
    augmentations: bool = MISSING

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
    label_smoothing: float = MISSING
    seed: int = MISSING

    cer_every: int = MISSING
    asr_model: str = MISSING
    sv_model: str = MISSING
    griffin_lim_iters: int = MISSING

    out_dir: str = MISSING


cs = ConfigStore.instance()
cs.store(name="unit_head_base_config", node=Config)


def load_decoder(path: str, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    decoder = UnitDecoder(**ckpt["model_kwargs"])
    decoder.load_state_dict(ckpt["model"])
    decoder.eval().to(device)
    for p in decoder.parameters():
        p.requires_grad_(False)
    return decoder, ckpt


def build_datasets(cfg: Config, centroids, unit_layer: int, device):
    common = {
        "data_root": cfg.data_root,
        "featurizer_model": cfg.featurizer_model,
        "input_layers": list(cfg.input_layers),
        "align_layer": cfg.align_layer,
        "unit_layer": unit_layer,
        "centroids": centroids,
        "device": device,
    }
    train_pairs = sentence_pairs(cfg.pairs_file, cfg.train_speakers)
    if cfg.use_phonemes:
        train_pairs += phoneme_pairs(
            cfg.data_root, exclude=cfg.phoneme_val_speakers, post_stages=cfg.phoneme_post_stages
        )
    train_ds = UnitPairDataset(
        train_pairs,
        split_name="train",
        segment_frames=cfg.segment_frames,
        augmentations=cfg.augmentations,
        **common,
    )
    val_sent_ds = UnitPairDataset(
        sentence_pairs(cfg.pairs_file, cfg.val_speakers), split_name="val_sent", **common
    )
    val_ph_ds = None
    if cfg.use_phonemes:
        val_ph_pairs = phoneme_pairs(
            cfg.data_root, speakers=cfg.phoneme_val_speakers, post_stages=cfg.phoneme_post_stages
        )
        val_ph_ds = UnitPairDataset(val_ph_pairs, split_name="val_phon", **common)
    return train_ds, val_sent_ds, val_ph_ds


def run_epoch(model, loader, device, cfg: Config, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count, n = 0.0, 0, 0, 0
    for feats, targets, mask in tqdm(loader, leave=False, disable=not training):
        feats, targets, mask = feats.to(device), targets.to(device), mask.to(device)
        with torch.set_grad_enabled(training), torch.autocast(device.type, dtype=torch.bfloat16):
            logits = model(feats, mask)
        loss = F.cross_entropy(
            logits.float().transpose(1, 2),
            targets,
            ignore_index=-100,
            label_smoothing=cfg.label_smoothing,
        )
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        correct += ((logits.argmax(-1) == targets) & mask).sum().item()
        count += mask.sum().item()
        total_loss += loss.item()
        n += 1
    return {"loss": total_loss / max(n, 1), "acc": correct / max(count, 1)}


class UnitCerProbe:
    def __init__(self, cfg: Config, ds: UnitPairDataset, decoder, n_mels: int, device):
        self.cfg, self.ds, self.decoder, self.n_mels, self.device = cfg, ds, decoder, n_mels, device
        root = Path(cfg.data_root)
        self.asr = GigaAMASR(cfg.asr_model, device)
        befores = [normalize_rms(load_audio(root / p["before"])) for p in ds.pairs]
        texts = load_sentence_texts(cfg.sentence_texts_file)
        self.refs = [sentence_text(texts, p["before"]) for p in ds.pairs]
        self.posts = [normalize_rms(load_audio(root / p["after"])) for p in ds.pairs]

        sv = SpeakerEmbedder(cfg.sv_model, device)
        refs, seen = [], {}
        for p, wav in zip(ds.pairs, befores, strict=True):
            if p["before"] not in seen:
                seen[p["before"]] = True
                refs.append(
                    {
                        "speaker": p["speaker"],
                        "sentence": Path(p["before"]).stem,
                        "xvec": sv.embed(wav),
                    }
                )
        del sv
        items = [{"speaker": p["speaker"], "sentence": Path(p["before"]).stem} for p in ds.pairs]
        self.spk = speaker_vectors(items, refs)

    @torch.no_grad()
    def decode(self, units: torch.Tensor, i: int) -> torch.Tensor:
        n_frames = self.ds.items[i]["n_mel_frames"]
        spk = self.spk[i][None].to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            return self.decoder(units[None].to(self.device), spk, n_frames)[0].float().cpu()

    @torch.no_grad()
    def predict_units(self, model, i: int) -> torch.Tensor:
        model.eval()
        feats = self.ds.items[i]["feats"][None].to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16):
            return model(feats)[0].argmax(dim=-1).cpu()

    def score(self, wavs: list[torch.Tensor]) -> dict[str, float]:
        hyps = self.asr.transcribe(wavs)
        return cer_stats([cer(r, h) for r, h in zip(self.refs, hyps, strict=True)])

    def to_wav(self, mel: torch.Tensor) -> torch.Tensor:
        return mel_to_wav(mel, self.n_mels, self.cfg.griffin_lim_iters)

    def baselines(self) -> dict[str, float]:
        warped = [self.to_wav(self.decode(self.ds.targets[i], i)) for i in range(len(self.ds))]
        out = {}
        for name, wavs in (("post_real", self.posts), ("pre_warped_units", warped)):
            for stat, v in self.score(wavs).items():
                out[f"val_cer_{stat}_{name}"] = v
        return out

    def evaluate(self, model) -> dict[str, float]:
        wavs = [
            self.to_wav(self.decode(self.predict_units(model, i), i)) for i in range(len(self.ds))
        ]
        return self.score(wavs)


def train(cfg: Config, device):
    seed_everything(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    decoder, dec_ckpt = load_decoder(cfg.unit_decoder_ckpt, device)
    centroids = dec_ckpt["centroids"]
    n_units, n_mels = centroids.shape[0], dec_ckpt["data_cfg"]["n_mels"]
    unit_layer = dec_ckpt["data_cfg"]["unit_layer"]
    if dec_ckpt["data_cfg"]["featurizer_model"] != cfg.featurizer_model:
        raise ValueError("featurizer_model must match the unit decoder's featurizer")

    train_ds, val_sent_ds, val_ph_ds = build_datasets(cfg, centroids, unit_layer, device)
    print(
        f"Pairs: train={len(train_ds)} val_sent={len(val_sent_ds)} val_phon={len(val_ph_ds or [])} "
        f"| n_units={n_units}"
    )
    loader_kw = {"batch_size": cfg.batch_size, "collate_fn": collate_unit_pairs, "num_workers": 2}
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kw)
    val_sent_loader = DataLoader(val_sent_ds, shuffle=False, **loader_kw)
    val_ph_loader = DataLoader(val_ph_ds, shuffle=False, **loader_kw) if val_ph_ds else None

    model_kwargs = {
        "n_input_layers": len(cfg.input_layers),
        "n_units": n_units,
        "d_model": cfg.d_model,
        "n_conv": cfg.n_conv,
        "n_transformer": cfg.n_transformer,
        "n_heads": cfg.n_heads,
        "dropout": cfg.dropout,
    }
    data_cfg = {
        "featurizer_model": cfg.featurizer_model,
        "input_layers": list(cfg.input_layers),
        "align_layer": cfg.align_layer,
        "unit_decoder_ckpt": cfg.unit_decoder_ckpt,
    }
    model = UnitHead(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"UnitHead: {n_params / 1e6:.2f}M params")
    mlflow.log_param("n_params", n_params)
    mlflow.log_metric(
        "train_mean_dtw_cost", float(np.mean([it["dtw_cost"] for it in train_ds.items]))
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.max_epochs)

    probe = UnitCerProbe(cfg, val_sent_ds, decoder, n_mels, device)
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
            "train_acc": tr["acc"],
            "val_sent_loss": val["loss"],
            "val_sent_acc": val["acc"],
        }
        if val_ph_loader is not None:
            ph = run_epoch(model, val_ph_loader, device, cfg)
            metrics["val_phon_loss"], metrics["val_phon_acc"] = ph["loss"], ph["acc"]
        return metrics

    def log_artifacts(tag: str, epoch: int):
        after_mel = compute_logmel(probe.posts[0][None].to(device), n_mels)[0].cpu()
        target_mel = probe.decode(probe.ds.targets[0], 0)
        pred_mel = probe.decode(probe.predict_units(model, 0), 0)
        names = ("После операции", "Цель: единицы до операции", "Предсказание")
        mels = (after_mel, target_mel, pred_mel)
        wav = probe.to_wav(pred_mel)
        log_epoch_artifacts(out_dir, tag, epoch, cfg.max_epochs, mels, wav, names)

    fit(
        scheduler=scheduler,
        max_epochs=cfg.max_epochs,
        max_patience=cfg.max_patience,
        cer_every=cfg.cer_every,
        run_epochs=run_epochs,
        evaluate_cer=lambda epoch: probe.evaluate(model),
        save=save,
        log_artifacts=log_artifacts,
        ckpt_prefix=out_dir / "best_unit_head",
        stop_metric="val_sent_acc",
        maximize=True,
    )


@hydra.main(version_base="1.3", config_path="../conf", config_name="train_unit_head")
def main(cfg: Config) -> None:
    run_experiment(cfg, train)


if __name__ == "__main__":
    main()
