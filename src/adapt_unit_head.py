import copy
import random
from dataclasses import dataclass
from pathlib import Path

import hydra
import mlflow
import numpy as np
import pandas as pd
import torch
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING
from torch.utils.data import DataLoader

from src.data.conversion_dataset import sentence_pairs
from src.data.unit_pairs import UnitPairDataset, collate_unit_pairs
from src.eval.metrics import cer
from src.models.unit_models import UnitHead
from src.train_unit_head import UnitCerProbe, load_decoder, run_epoch
from src.train_utils import run_experiment, seed_everything


@dataclass
class Config:
    """Schema only: values live in conf/adapt_unit_head.yaml."""

    model: str = MISSING
    unit_head_ckpt: str = MISSING

    pairs_file: str = MISSING
    sentence_texts_file: str = MISSING
    data_root: str = MISSING
    speakers: list[int] = MISSING
    segment_frames: int = MISSING
    augmentations: bool = MISSING

    n_folds: int = MISSING
    epochs: int = MISSING
    lr: float = MISSING
    weight_decay: float = MISSING
    batch_size: int = MISSING
    label_smoothing: float = MISSING
    seed: int = MISSING

    asr_model: str = MISSING
    sv_model: str = MISSING
    griffin_lim_iters: int = MISSING

    out_dir: str = MISSING


cs = ConfigStore.instance()
cs.store(name="adapt_unit_head_base_config", node=Config)


def phrase_folds(pairs: list[dict], n_folds: int, seed: int) -> list[int]:
    """Fold index for every pair; folds are formed from phrases, not from pairs."""
    phrases = sorted({Path(p["before"]).stem for p in pairs}, key=int)
    random.Random(seed).shuffle(phrases)
    fold_of = {ph: i for i, chunk in enumerate(np.array_split(phrases, n_folds)) for ph in chunk}
    return [fold_of[Path(p["before"]).stem] for p in pairs]


def subset(ds: UnitPairDataset, idx: list[int], train: bool, cfg: Config) -> UnitPairDataset:
    sub = copy.copy(ds)
    sub.pairs = [ds.pairs[i] for i in idx]
    sub.items = [ds.items[i] for i in idx]
    sub.targets = [ds.targets[i] for i in idx]
    sub.segment_frames = cfg.segment_frames if train else None
    sub.augmentations = cfg.augmentations if train else False
    return sub


def item_cers(probe: UnitCerProbe, wavs: list[torch.Tensor], idx: list[int]) -> list[float]:
    hyps = probe.asr.transcribe(wavs)
    return [cer(probe.refs[i], h) for i, h in zip(idx, hyps, strict=True)]


def head_cers(probe: UnitCerProbe, model, idx: list[int]) -> list[float]:
    wavs = [probe.to_wav(probe.decode(probe.predict_units(model, i), i)) for i in idx]
    return item_cers(probe, wavs, idx)


def clipped_mean(values) -> float:
    return float(np.clip(np.asarray(values, dtype=float), 0, 1).mean())


def adapt_speaker(cfg: Config, speaker: int, head_ckpt: dict, decoder, dec_ckpt, device):
    centroids = dec_ckpt["centroids"]
    data_cfg = head_ckpt["data_cfg"]
    ds = UnitPairDataset(
        sentence_pairs(cfg.pairs_file, [speaker]),
        data_root=cfg.data_root,
        featurizer_model=data_cfg["featurizer_model"],
        input_layers=data_cfg["input_layers"],
        align_layer=data_cfg["align_layer"],
        unit_layer=dec_ckpt["data_cfg"]["unit_layer"],
        centroids=centroids,
        device=device,
        split_name=f"adapt_s{speaker}",
    )
    probe = UnitCerProbe(cfg, ds, decoder, dec_ckpt["data_cfg"]["n_mels"], device)
    every = list(range(len(ds)))

    base = UnitHead(**head_ckpt["model_kwargs"]).to(device)
    base.load_state_dict(head_ckpt["model"])
    rows = pd.DataFrame(
        {
            "speaker": speaker,
            "fold": phrase_folds(ds.pairs, cfg.n_folds, cfg.seed),
            "sentence": [Path(p["before"]).stem for p in ds.pairs],
            "after": [p["after"] for p in ds.pairs],
            "dtw_cost": [it["dtw_cost"] for it in ds.items],
            "cer_post_real": item_cers(probe, probe.posts, every),
            "cer_ceiling": item_cers(
                probe, [probe.to_wav(probe.decode(ds.targets[i], i)) for i in every], every
            ),
            "cer_base": head_cers(probe, base, every),
            "cer_adapted": np.nan,
        }
    )

    folds = []
    loader_kw = {"batch_size": cfg.batch_size, "collate_fn": collate_unit_pairs}
    for fold in range(cfg.n_folds):
        seed_everything(cfg.seed + fold)
        held = rows.index[rows["fold"] == fold].tolist()
        train_idx = rows.index[rows["fold"] != fold].tolist()
        train_loader = DataLoader(subset(ds, train_idx, True, cfg), shuffle=True, **loader_kw)
        held_loader = DataLoader(subset(ds, held, False, cfg), shuffle=False, **loader_kw)

        model = copy.deepcopy(base)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        held_base = run_epoch(model, held_loader, device, cfg)
        for _ in range(cfg.epochs):
            tr = run_epoch(model, train_loader, device, cfg, optimizer)
        held_adapted = run_epoch(model, held_loader, device, cfg)
        rows.loc[held, "cer_adapted"] = head_cers(probe, model, held)

        part = rows.loc[held]
        folds.append(
            {
                "speaker": speaker,
                "fold": fold,
                "n_train": len(train_idx),
                "n_held": len(held),
                "post_real": clipped_mean(part["cer_post_real"]),
                "ceiling": clipped_mean(part["cer_ceiling"]),
                "base": clipped_mean(part["cer_base"]),
                "adapted": clipped_mean(part["cer_adapted"]),
                "train_acc": tr["acc"],
                "held_acc_base": held_base["acc"],
                "held_acc_adapted": held_adapted["acc"],
            }
        )
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in folds[-1].items()})
        del model, optimizer
        torch.cuda.empty_cache()

    del probe
    torch.cuda.empty_cache()
    return rows, pd.DataFrame(folds)


def train(cfg: Config, device):
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    head_ckpt = torch.load(cfg.unit_head_ckpt, map_location="cpu", weights_only=False)
    decoder, dec_ckpt = load_decoder(head_ckpt["data_cfg"]["unit_decoder_ckpt"], device)

    all_rows, all_folds = [], []
    for speaker in cfg.speakers:
        rows, folds = adapt_speaker(cfg, speaker, head_ckpt, decoder, dec_ckpt, device)
        all_rows.append(rows)
        all_folds.append(folds)
        summary = {
            f"s{speaker}_{name}": clipped_mean(rows[f"cer_{name}"])
            for name in ("post_real", "ceiling", "base", "adapted")
        }
        summary[f"s{speaker}_folds_better"] = int((folds["adapted"] < folds["post_real"]).sum())
        mlflow.log_metrics(summary)
        print(f"Speaker {speaker}:", {k: round(v, 3) for k, v in summary.items()})
        # written after every speaker: a crash later keeps what is done
        pd.concat(all_rows).to_csv(out_dir / "items.csv", index=False)
        pd.concat(all_folds).to_csv(out_dir / "folds.csv", index=False)

    for name in ("items.csv", "folds.csv"):
        mlflow.log_artifact(str(out_dir / name))


@hydra.main(version_base="1.3", config_path="../conf", config_name="adapt_unit_head")
def main(cfg: Config) -> None:
    run_experiment(cfg, train)


if __name__ == "__main__":
    main()
