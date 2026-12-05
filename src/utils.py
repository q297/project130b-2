import hashlib
import json
import random
from functools import cache
from pathlib import Path

import numpy as np
import torch


def cache_key(*parts, length: int = 10) -> str:
    """MD5 hash of JSON-serializable parts (for a cache name dependent on call parameters)"""
    key = json.dumps(list(parts), sort_keys=True).encode()
    return hashlib.md5(key).hexdigest()[:length]


@cache
def mel_filters(device, n_mels: int) -> torch.Tensor:
    """
    load the mel filterbank matrix for projecting STFT into a Mel spectrogram.
    Allows decoupling librosa dependency; saved using:

        np.savez_compressed(
            "mel_filters.npz",
            mel_80=librosa.filters.mel(sr=16000, n_fft=400, n_mels=80),
            mel_128=librosa.filters.mel(sr=16000, n_fft=400, n_mels=128),
        )
    """
    assert n_mels in {80, 128}, f"Unsupported n_mels: {n_mels}"

    filters_path = Path(__file__).parent / "data" / "assets" / "mel_filters.npz"
    with np.load(filters_path, allow_pickle=False) as f:
        return torch.from_numpy(f[f"mel_{n_mels}"]).to(device)


def compute_logmel(
    signal: torch.Tensor, n_mels: int, n_fft: int = 400, hop_length: int = 160
) -> torch.Tensor:
    """Whisper-style normalized LogMel of a [1, T] signal."""
    window = torch.hann_window(n_fft, device=signal.device)
    stft = torch.stft(
        signal,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        return_complex=True,
    )
    magnitudes = stft[..., :-1].abs() ** 2

    filters = mel_filters(signal.device, n_mels)
    mel_spec = filters @ magnitudes
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec


def spec_augment(
    logmel: torch.Tensor,
    freq_mask_param: int = 15,
    time_mask_param: int = 60,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
) -> torch.Tensor:
    """
    SpecAugment applied to a cached logmel spectrogram.

    logmel: [C, F, T],
    """
    logmel = logmel.clone()
    _, n_mels, n_frames = logmel.shape

    for _ in range(num_freq_masks):
        f = random.randint(0, freq_mask_param)
        if f > 0:
            f0 = random.randint(0, max(0, n_mels - f))
            logmel[:, f0 : f0 + f, :] = 0.0

    for _ in range(num_time_masks):
        t = random.randint(0, time_mask_param)
        if t > 0:
            t0 = random.randint(0, max(0, n_frames - t))
            logmel[:, :, t0 : t0 + t] = 0.0

    return logmel
