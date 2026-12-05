import hashlib
import json
from pathlib import Path

import torch
from torch import Tensor
from torchcodec.decoders import AudioDecoder

from .hifigan.models import Generator as HiFiGAN
from .hifigan.utils import AttrDict
from .wavlm.WavLM import WavLM, WavLMConfig

SAMPLE_RATE = 16000
HOP_LENGTH = 320  # WavLM frame = 20 ms
WAVLM_LAYER = 6


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> Tensor:
    """Mono waveform [T] resampled to `sample_rate`."""
    dec = AudioDecoder(str(path), sample_rate=sample_rate, num_channels=1)
    return dec.get_all_samples().data[0]


def trim_silence(wav: Tensor, top_db: float = 40.0, margin_s: float = 0.1) -> Tensor:
    """Cut leading/trailing frames quieter than `top_db` below the loudest frame
    (replaces torchaudio's Vad used in the original matcher)"""
    frame = HOP_LENGTH
    n = wav.shape[-1] // frame
    if n == 0:
        return wav
    rms = wav[: n * frame].reshape(n, frame).pow(2).mean(dim=1).clamp_min(1e-10)
    db = 10 * torch.log10(rms)
    voiced = torch.nonzero(db > db.max() - top_db).squeeze(1)
    if voiced.numel() == 0:
        return wav
    margin = int(margin_s * SAMPLE_RATE)
    start = max(int(voiced[0]) * frame - margin, 0)
    end = min((int(voiced[-1]) + 1) * frame + margin, wav.shape[-1])
    return wav[start:end]


def normalize_rms(wav: Tensor, target_db: float = -20.0) -> Tensor:
    rms = wav.pow(2).mean().clamp_min(1e-10).sqrt()
    wav = wav * (10 ** (target_db / 20) / rms)
    peak = wav.abs().max()
    return wav / peak * 0.99 if peak > 0.99 else wav


def _cosine_dist(query: Tensor, pool: Tensor) -> Tensor:
    query = torch.nn.functional.normalize(query, dim=-1)
    pool = torch.nn.functional.normalize(pool, dim=-1)
    return 1 - query @ pool.T


class KNNVC:
    def __init__(
        self,
        wavlm_ckpt: str | Path,
        hifigan_ckpt: str | Path,
        device: torch.device,
        cache_dir: str | Path | None = None,
    ):
        self.device = device
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

        ckpt = torch.load(wavlm_ckpt, map_location="cpu", weights_only=False)
        self.wavlm = WavLM(WavLMConfig(ckpt["cfg"]))
        self.wavlm.load_state_dict(ckpt["model"])
        self.wavlm.eval().to(device)

        with open(Path(__file__).parent / "hifigan" / "config_v1_wavlm.json") as f:
            h = AttrDict(json.load(f))
        self.hifigan = HiFiGAN(h)
        state = torch.load(hifigan_ckpt, map_location="cpu", weights_only=False)
        self.hifigan.load_state_dict(state["generator"])
        self.hifigan.eval()
        self.hifigan.remove_weight_norm()
        self.hifigan.to(device)

    @torch.inference_mode()
    def features_from_wav(self, wav: Tensor) -> Tensor:
        """[T] waveform at 16 kHz -> [N, 1024] WavLM layer-6 features (CPU)"""
        x = wav[None].to(self.device, dtype=torch.float32)
        feats = self.wavlm.extract_features(x, output_layer=WAVLM_LAYER, ret_layer_results=False)[0]
        return feats.squeeze(0).float().cpu()

    def get_features(self, path: str | Path, trim: bool = False) -> Tensor:
        """Features of one file, cached on disk by file content hash"""
        cache_file = None
        if self.cache_dir is not None:
            with open(path, "rb") as f:
                digest = hashlib.md5(f.read()).hexdigest()
            cache_file = self.cache_dir / f"{digest}_l{WAVLM_LAYER}_trim{int(trim)}.pt"
            if cache_file.exists():
                return torch.load(cache_file, weights_only=True).float()

        wav = load_audio(path)
        if trim:
            wav = trim_silence(wav)
        feats = self.features_from_wav(wav)

        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(feats.half(), cache_file)
        return feats

    def get_matching_set(self, paths: list[str | Path]) -> Tensor:
        return torch.cat([self.get_features(p, trim=True) for p in paths], dim=0)

    @torch.inference_mode()
    def match(self, query: Tensor, matching_set: Tensor, topk: int = 4) -> Tensor:
        """Replace every query frame by the mean of its `topk` nearest matching-set frames"""
        query = query.to(self.device)
        pool = matching_set.to(self.device)
        best = _cosine_dist(query, pool).topk(k=topk, largest=False, dim=-1)
        return pool[best.indices].mean(dim=1).cpu()

    @torch.inference_mode()
    def vocode(self, feats: Tensor) -> Tensor:
        """[N, 1024] features -> [T] waveform at 16 kHz (RMS-normalized)"""
        wav = self.hifigan(feats[None].to(self.device)).squeeze().float().cpu()
        return normalize_rms(wav)

    def convert(self, source: str | Path, matching_set: Tensor, topk: int = 4) -> Tensor:
        return self.vocode(self.match(self.get_features(source), matching_set, topk=topk))
