import random
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset
from tqdm import tqdm

from src.data.alignment import WavLMFeaturizer, dtw_mapping
from src.data.units import UnitResynthesizer, assign_units
from src.models.knnvc import load_audio
from src.models.knnvc.knnvc import normalize_rms
from src.utils import cache_key

CACHE_DIR = Path(__file__).parent / "assets" / "unit_pairs"
MEL_HOP = 160


def prepare_unit_pair(
    before_path: str | Path,
    after_path: str | Path,
    featurizer: WavLMFeaturizer,
    input_layers: list[int],
    align_layer: int,
    unit_layer: int,
) -> dict:
    before = normalize_rms(load_audio(before_path))
    after = normalize_rms(load_audio(after_path))
    pos = {layer: i for i, layer in enumerate(featurizer.layers)}
    after_hidden, before_hidden = featurizer(after), featurizer(before)
    mapping, cost = dtw_mapping(after_hidden[pos[align_layer]], before_hidden[pos[align_layer]])
    return {
        "feats": after_hidden[[pos[layer] for layer in input_layers]],  # [L, N_after, D]
        "before_unit_feats": before_hidden[pos[unit_layer]],  # [N_before, D]
        "mapping": torch.from_numpy(
            mapping
        ).float(),  # [N_after] -> fractional frame of the recording before the operation
        "n_mel_frames": after.shape[-1] // MEL_HOP,
        "dtw_cost": cost,
    }


def warp_units(before_units: Tensor, mapping: Tensor) -> Tensor:
    """Records unit before operation on the scale of the recording after operation: [N_after]"""
    idx = mapping.round().long().clamp(0, before_units.shape[0] - 1)
    return before_units[idx]


class UnitPairDataset(Dataset):
    def __init__(
        self,
        pairs: list[dict],
        data_root: str | Path,
        featurizer_model: str,
        input_layers: list[int],
        align_layer: int,
        unit_layer: int,
        centroids: Tensor,
        device: torch.device,
        split_name: str,
        segment_frames: int | None = None,
        augmentations: bool = False,
    ):
        self.pairs = pairs
        self.segment_frames = segment_frames
        self.augmentations = augmentations

        digest = cache_key(pairs, featurizer_model, input_layers, align_layer, unit_layer, "rms")
        cache_file = CACHE_DIR / f"{split_name}_{digest}.pt"
        if cache_file.exists():
            print(f"Loading cached unit pairs from {cache_file}")
            self.items = torch.load(cache_file, weights_only=True)
        else:
            layers = sorted(set(input_layers) | {align_layer, unit_layer})
            featurizer = WavLMFeaturizer(featurizer_model, device, layers)
            root = Path(data_root)
            self.items = [
                prepare_unit_pair(
                    root / p["before"],
                    root / p["after"],
                    featurizer,
                    input_layers,
                    align_layer,
                    unit_layer,
                )
                for p in tqdm(pairs, desc=f"Precompute {split_name}")
            ]
            del featurizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.items, cache_file)
            print(f"Cached {len(self.items)} unit pairs → {cache_file}")

        self.targets = [
            warp_units(assign_units(it["before_unit_feats"], centroids), it["mapping"])
            for it in self.items
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        feats, target = self.items[idx]["feats"], self.targets[idx]
        n = target.shape[0]
        feats = feats[:, :n]
        seg = self.segment_frames
        if seg is not None and n > seg:
            start = random.randint(0, n - seg)
            feats, target = feats[:, start : start + seg], target[start : start + seg]
        if self.augmentations:
            feats = feats.clone()
            for _ in range(2):  # time masking, as in SpecAugment
                width = random.randint(0, min(10, feats.shape[1] // 4))
                t0 = random.randint(0, feats.shape[1] - width)
                feats[:, t0 : t0 + width] = 0
        return feats, target


def collate_unit_pairs(batch):
    """feats [B, L, N, D], targets [B, N] (padding -100), mask [B, N]."""
    n_layers, _, dim = batch[0][0].shape
    max_n = max(b[1].shape[0] for b in batch)
    feats = torch.zeros(len(batch), n_layers, max_n, dim, dtype=batch[0][0].dtype)
    targets = torch.full((len(batch), max_n), -100, dtype=torch.long)
    mask = torch.zeros(len(batch), max_n, dtype=torch.bool)
    for i, (f, t) in enumerate(batch):
        feats[i, :, : f.shape[1]] = f
        targets[i, : t.shape[0]] = t
        mask[i, : t.shape[0]] = True
    return feats, targets, mask


class UnitConverter:
    """Inference: record before operation -> UnitHead -> units -> decoder -> Griffin-Lim."""

    def __init__(self, head_ckpt: str | Path, device: torch.device, griffin_lim_iters: int = 64):
        from src.models.unit_models import UnitHead

        ckpt = torch.load(head_ckpt, map_location="cpu", weights_only=False)
        self.cfg = ckpt["data_cfg"]
        self.head = UnitHead(**ckpt["model_kwargs"])
        self.head.load_state_dict(ckpt["model"])
        self.head.eval().to(device)
        self.resynth = UnitResynthesizer(self.cfg["unit_decoder_ckpt"], device, griffin_lim_iters)
        self.featurizer = WavLMFeaturizer(
            self.cfg["featurizer_model"], device, self.cfg["input_layers"]
        )
        self.device = device

    @torch.inference_mode()
    def predict_units(self, wav: Tensor) -> Tensor:
        feats = self.featurizer(normalize_rms(wav))[None].to(self.device)
        return self.head(feats)[0].argmax(dim=-1).cpu()

    def convert(self, wav: Tensor, spk: Tensor) -> Tensor:
        from src.data.conversion_dataset import mel_to_wav

        mel = self.resynth.decode_mel(self.predict_units(wav), spk, wav.shape[-1] // MEL_HOP)
        return mel_to_wav(mel, self.resynth.cfg["n_mels"], self.resynth.griffin_lim_iters)
