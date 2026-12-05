"""Discrete speech units and data for the "units -> LogMel" decoder".

Unit is cluster number in k-means clustering of WavLM features (layer 6, 50 frames/s). The dictionary
is built only from recordings before the operation. The decoder learns to reconstruct LogMel recordings
before the operation from its own units and the speaker's voice vector (x-vector), so
alignment of pairs is not needed here.
"""

import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset
from tqdm import tqdm

from src.data.alignment import WavLMFeaturizer
from src.eval.metrics import SpeakerEmbedder
from src.models.knnvc import load_audio
from src.models.knnvc.knnvc import normalize_rms
from src.utils import cache_key, compute_logmel

CACHE_DIR = Path(__file__).parent / "assets" / "units"


def before_recordings(pairs: list[dict]) -> list[dict]:
    """Unique pre-operative records from the list of pairs (a single record may appear in multiple pairs)"""
    seen, recs = set(), []
    for p in pairs:
        if p["before"] in seen:
            continue
        seen.add(p["before"])
        recs.append(
            {
                "path": p["before"],
                "speaker": p["speaker"],
                "sentence": Path(p["before"]).stem,
                "kind": p["kind"],
            }
        )
    return recs


def extract_recordings(
    recs: list[dict],
    data_root: str | Path,
    featurizer_model: str,
    unit_layer: int,
    sv_model: str,
    n_mels: int,
    normalize_loudness: bool,
    device: torch.device,
    split_name: str,
) -> list[dict]:
    """For each recording: WavLM features [N, 768], LogMel [n_mels, T], x-vector [512]. With caching"""
    digest = cache_key(
        [r["path"] for r in recs],
        featurizer_model,
        unit_layer,
        sv_model,
        n_mels,
        normalize_loudness,
    )
    cache_file = CACHE_DIR / f"{split_name}_{digest}.pt"
    if cache_file.exists():
        print(f"Loading cached recordings from {cache_file}")
        return torch.load(cache_file, weights_only=True)

    featurizer = WavLMFeaturizer(featurizer_model, device, [unit_layer])
    sv = SpeakerEmbedder(sv_model, device)
    root = Path(data_root)
    items = []
    for r in tqdm(recs, desc=f"Extract {split_name}"):
        wav = load_audio(root / r["path"])
        if normalize_loudness:
            wav = normalize_rms(wav)
        items.append(
            {
                **r,
                "feats": featurizer(wav)[0],
                "mel": compute_logmel(wav[None].to(device), n_mels)[0].cpu(),
                "xvec": sv.embed(wav),
            }
        )
    del featurizer, sv
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(items, cache_file)
    print(f"Cached {len(items)} recordings → {cache_file}")
    return items


def fit_kmeans(feats: Tensor, n_units: int, seed: int) -> Tensor:
    from sklearn.cluster import MiniBatchKMeans

    km = MiniBatchKMeans(
        n_clusters=n_units, batch_size=10_000, n_init=3, max_iter=300, random_state=seed
    )
    km.fit(feats.float().numpy())
    return torch.from_numpy(km.cluster_centers_).float()


def assign_units(feats: Tensor, centroids: Tensor, chunk: int = 20_000) -> Tensor:
    """[N, D] -> [N] indices of the nearest centroids"""
    feats = feats.float()
    return torch.cat(
        [
            torch.cdist(feats[i : i + chunk], centroids).argmin(dim=1)
            for i in range(0, len(feats), chunk)
        ]
    )


def unit_perplexity(units: Tensor, n_units: int) -> float:
    """exp(entropy) of the unit distribution: the number of units actually in use"""
    p = torch.bincount(units, minlength=n_units).float()
    p = p / p.sum()
    return float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum()))


def speaker_vectors(items: list[dict], refs: list[dict] | None = None) -> list[Tensor]:
    """Voice vector for each recording: the average x-vector of recordings
    by the same speaker from `refs` (by default, from `items`),
    excluding recordings of the same phrase. It is constructed similarly during inference,
    where other pre-surgery recordings of the patient are available"""
    refs = items if refs is None else refs
    by_speaker: dict[str, list[dict]] = {}
    for r in refs:
        by_speaker.setdefault(r["speaker"], []).append(r)
    vectors = []
    for it in items:
        others = [
            r["xvec"] for r in by_speaker.get(it["speaker"], []) if r["sentence"] != it["sentence"]
        ]
        stack = torch.stack(others) if others else it["xvec"][None]
        vectors.append(F.normalize(stack.mean(dim=0), dim=-1))
    return vectors


class UnitDecoderDataset(Dataset):
    def __init__(
        self,
        items: list[dict],
        centroids: Tensor,
        segment_frames: int | None = None,
        unit_noise: float = 0.0,
    ):
        self.items = items
        self.n_units = centroids.shape[0]
        self.units = [assign_units(it["feats"], centroids) for it in items]
        self.spk = speaker_vectors(items)
        self.segment_frames = segment_frames
        self.unit_noise = unit_noise

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        units, mel = self.units[idx], self.items[idx]["mel"]
        seg = self.segment_frames
        if seg is not None and mel.shape[-1] > seg:
            start = 2 * random.randint(
                0, (mel.shape[-1] - seg) // 2
            )  # 2 mel-frames per WavLM frame
            mel = mel[:, start : start + seg]
            units = units[start // 2 : (start + seg + 1) // 2]
        if self.unit_noise > 0:
            # simulation of future model errors after -> units
            flip = torch.rand(units.shape) < self.unit_noise
            units = torch.where(flip, torch.randint(0, self.n_units, units.shape), units)
        return units, mel, self.spk[idx]


def collate_units(batch):
    """units [B, N] (padding 0), mel [B, F, T], mask [B, T], spk [B, D]."""
    max_n = max(b[0].shape[0] for b in batch)
    max_t = max(b[1].shape[-1] for b in batch)
    n_mels = batch[0][1].shape[0]
    units = torch.zeros(len(batch), max_n, dtype=torch.long)
    mel = torch.zeros(len(batch), n_mels, max_t)
    mask = torch.zeros(len(batch), max_t, dtype=torch.bool)
    for i, (u, m, _) in enumerate(batch):
        units[i, : u.shape[0]] = u
        mel[i, :, : m.shape[-1]] = m
        mask[i, : m.shape[-1]] = True
    spk = torch.stack([b[2] for b in batch])
    return units, mel, mask, spk


class UnitResynthesizer:
    """Inference: the record before operation -> units -> decoder -> LogMel -> Griffin-Lim."""

    def __init__(self, ckpt_path: str | Path, device: torch.device, griffin_lim_iters: int = 64):
        from src.models.unit_models import UnitDecoder

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = ckpt["data_cfg"]
        self.centroids = ckpt["centroids"]
        self.decoder = UnitDecoder(**ckpt["model_kwargs"])
        self.decoder.load_state_dict(ckpt["model"])
        self.decoder.eval().to(device)
        self.featurizer = WavLMFeaturizer(
            self.cfg["featurizer_model"], device, [self.cfg["unit_layer"]]
        )
        self.device = device
        self.griffin_lim_iters = griffin_lim_iters

    def units(self, wav: Tensor) -> Tensor:
        if self.cfg["normalize_loudness"]:
            wav = normalize_rms(wav)
        return assign_units(self.featurizer(wav)[0], self.centroids)

    @torch.inference_mode()
    def decode_mel(self, units: Tensor, spk: Tensor, n_frames: int) -> Tensor:
        return (
            self.decoder(units[None].to(self.device), spk[None].to(self.device), n_frames)[0]
            .float()
            .cpu()
        )

    def resynth(self, wav: Tensor, spk: Tensor) -> Tensor:
        from src.data.conversion_dataset import mel_to_wav

        n_frames = wav.shape[-1] // 160
        mel = self.decode_mel(self.units(wav), spk, n_frames)
        return mel_to_wav(mel, self.cfg["n_mels"], self.griffin_lim_iters)
