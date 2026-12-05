"""Pairs alignment after -> before for training conversion head.

Each element: WavLM features of the record after the operation, its LogMel and LogMel of the record before
the operation, warped by DTW to the scale of the record after. Sources of pairs:
  - sentences: table pair_dataset.ods (before, after, speaker);
  - phonemes: data/phonems/<group>/<speaker>/1/<n>.wav <-->.../<stage 2..4>/<n>.wav.
"""

import random
from collections.abc import Iterable
from pathlib import Path

import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from src.data.alignment import WavLMFeaturizer, dtw_mapping, warp_mel
from src.data.paired_dataset import _load_pairs
from src.models.knnvc import load_audio
from src.models.knnvc.knnvc import normalize_rms
from src.utils import cache_key, compute_logmel, spec_augment

CACHE_DIR = Path(__file__).parent / "assets" / "conversion"


def sentence_pairs(pairs_file: str, speakers: Iterable[int]) -> list[dict]:
    df = _load_pairs(pairs_file)
    df = df[df["speaker"].astype(int).isin({int(s) for s in speakers})]
    return [
        {"before": r.before, "after": r.after, "speaker": f"s{int(r.speaker)}", "kind": "sentence"}
        for r in df.itertuples()
    ]


def phoneme_pairs(
    data_root: str | Path,
    speakers: Iterable[str] | None = None,
    exclude: Iterable[str] = (),
    post_stages: Iterable[int] = (2, 3, 4),
) -> list[dict]:
    root = Path(data_root)
    keep = set(speakers) if speakers is not None else None
    exclude = set(exclude)
    pairs = []
    for spk_dir in sorted((root / "data" / "phonems").glob("*/*")):
        spk = f"{spk_dir.parent.name}/{spk_dir.name}"
        if (keep is not None and spk not in keep) or spk in exclude:
            continue
        for before in sorted((spk_dir / "1").glob("*.wav")):
            for stage in post_stages:
                after = spk_dir / str(stage) / before.name
                if after.exists():
                    pairs.append(
                        {
                            "before": str(before.relative_to(root)),
                            "after": str(after.relative_to(root)),
                            "speaker": spk,
                            "kind": "phoneme",
                        }
                    )
    return pairs


def prepare_item(
    before_path: str | Path,
    after_path: str | Path,
    featurizer: WavLMFeaturizer,
    input_layers: list[int],
    align_layer: int,
    n_mels: int,
    normalize_loudness: bool = False,
) -> dict:
    """Features, LogMel and alignment targets for one pair"""
    device = featurizer.device
    before, after = load_audio(before_path), load_audio(after_path)
    if normalize_loudness:
        before, after = normalize_rms(before), normalize_rms(after)
    after_mel = compute_logmel(after[None].to(device), n_mels)[0].cpu()
    before_mel = compute_logmel(before[None].to(device), n_mels)[0].cpu()

    layer_pos = {layer: i for i, layer in enumerate(featurizer.layers)}
    after_hidden = featurizer(after)
    before_hidden = featurizer(before)
    mapping, cost = dtw_mapping(
        after_hidden[layer_pos[align_layer]], before_hidden[layer_pos[align_layer]]
    )
    target_mel = warp_mel(before_mel, mapping, after_mel.shape[-1])
    feats = after_hidden[[layer_pos[layer] for layer in input_layers]]
    return {"feats": feats, "after_mel": after_mel, "target_mel": target_mel, "dtw_cost": cost}


class HeadConverter:
    """Inference: audio after operation -> predicted LogMel -> Griffin-Lim"""

    def __init__(self, ckpt_path: str | Path, device: torch.device, griffin_lim_iters: int = 64):
        from src.models.conversion_head import ConversionHead

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = ckpt["data_cfg"]
        self.head = ConversionHead(**ckpt["model_kwargs"])
        self.head.load_state_dict(ckpt["model"])
        self.head.eval().to(device)
        self.featurizer = WavLMFeaturizer(
            self.cfg["featurizer_model"], device, self.cfg["input_layers"]
        )
        self.device = device
        self.griffin_lim_iters = griffin_lim_iters

    @torch.inference_mode()
    def predict_mel(self, wav: torch.Tensor) -> torch.Tensor:
        if self.cfg.get("normalize_loudness", False):
            wav = normalize_rms(wav)
        after_mel = compute_logmel(wav[None].to(self.device), self.cfg["n_mels"])  # [1, F, T]
        feats = self.featurizer(wav)[None].to(self.device)
        return self.head(feats, after_mel)[0].float().cpu()

    def convert(self, wav: torch.Tensor) -> torch.Tensor:
        return mel_to_wav(self.predict_mel(wav), self.cfg["n_mels"], self.griffin_lim_iters)


def mel_to_wav(logmel: torch.Tensor, n_mels: int, griffin_lim_iters: int = 64) -> torch.Tensor:
    from src.visualizations.viz_utils import _logmel_to_waveform

    with torch.random.fork_rng():
        torch.manual_seed(0)
        wav = _logmel_to_waveform(
            logmel.float().cpu(), n_mels=n_mels, griffin_lim_iters=griffin_lim_iters
        )
    return normalize_rms(wav[0])


class ConversionDataset(Dataset):
    def __init__(
        self,
        pairs: list[dict],
        data_root: str | Path,
        featurizer_model: str,
        input_layers: list[int],
        align_layer: int,
        n_mels: int,
        device: torch.device,
        split_name: str,
        segment_frames: int | None = None,
        augmentations: bool = False,
        normalize_loudness: bool = False,
    ):
        self.pairs = pairs
        self.segment_frames = segment_frames
        self.augmentations = augmentations

        key_parts = [pairs, featurizer_model, input_layers, align_layer, n_mels]
        if normalize_loudness:
            key_parts.append("rms")
        digest = cache_key(*key_parts)
        cache_file = CACHE_DIR / f"{split_name}_{n_mels}mels_{digest}.pt"

        if cache_file.exists():
            print(f"Loading cached conversion pairs from {cache_file}")
            self.items = torch.load(cache_file, weights_only=True)
        else:
            layers = sorted(set(input_layers) | {align_layer})
            featurizer = WavLMFeaturizer(featurizer_model, device, layers)
            root = Path(data_root)
            self.items = [
                prepare_item(
                    root / p["before"],
                    root / p["after"],
                    featurizer,
                    input_layers,
                    align_layer,
                    n_mels,
                    normalize_loudness,
                )
                for p in tqdm(pairs, desc=f"Precompute {split_name}")
            ]
            del featurizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.items, cache_file)
            print(f"Cached {len(self.items)} pairs → {cache_file}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        feats, after_mel, target_mel = item["feats"], item["after_mel"], item["target_mel"]
        n_frames = after_mel.shape[-1]

        seg = self.segment_frames
        if seg is not None and n_frames > seg:
            start = 2 * random.randint(
                0, (n_frames - seg) // 2
            )  # even start: 2 mel-frame on each WavLM
            after_mel = after_mel[:, start : start + seg]
            target_mel = target_mel[:, start : start + seg]
            feats = feats[:, start // 2 : (start + seg + 1) // 2]

        if self.augmentations:
            after_mel = spec_augment(after_mel[None])[0]
        return feats, after_mel, target_mel


def collate_conversion(batch):
    """Padding to maximum length in batch. Returns feats [B,L,N,D], after/target [B,F,T], mask [B,T]"""
    n_layers, _, dim = batch[0][0].shape
    n_mels = batch[0][1].shape[0]
    max_t = max(b[1].shape[-1] for b in batch)
    max_n = max(b[0].shape[1] for b in batch)
    feats = torch.zeros(len(batch), n_layers, max_n, dim, dtype=batch[0][0].dtype)
    after = torch.zeros(len(batch), n_mels, max_t)
    target = torch.zeros(len(batch), n_mels, max_t)
    mask = torch.zeros(len(batch), max_t, dtype=torch.bool)
    for i, (f, a, t) in enumerate(batch):
        feats[i, :, : f.shape[1]] = f
        after[i, :, : a.shape[-1]] = a
        target[i, :, : t.shape[-1]] = t
        mask[i, : a.shape[-1]] = True
    return feats, after, target, mask
