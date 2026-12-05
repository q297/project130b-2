from pathlib import Path

import librosa.display
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.audio_ops import GriffinLim


def _to_2d_numpy(x: torch.Tensor | np.ndarray) -> np.ndarray:
    arr = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    while arr.ndim > 2:
        arr = arr[0]
    return arr


def save_spectrogram_triplet(
    real_a: torch.Tensor | np.ndarray,
    real_b: torch.Tensor | np.ndarray,
    fake_b: torch.Tensor | np.ndarray,
    path: str | Path,
    title: str = "",
    sr: int = 16000,
    n_mels: int = 128,
    names: tuple[str, str, str] = ("После операции", "До операции", "Сгенерировано"),
) -> None:
    a = _to_2d_numpy(real_a)
    b = _to_2d_numpy(real_b)
    f = _to_2d_numpy(fake_b)
    vmin = float(min(a.min(), b.min(), f.min()))
    vmax = float(max(a.max(), b.max(), f.max()))

    mel_freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=0.0, fmax=sr / 2)
    n_ticks = 6
    tick_indices = np.linspace(0, n_mels - 1, n_ticks, dtype=int)
    tick_labels = [f"{mel_freqs[i]:.0f}" for i in tick_indices]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, img, name in zip(axes, (a, b, f), names):
        im = ax.imshow(
            img,
            aspect="auto",
            origin="lower",
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(name)
        ax.set_xlabel("Frame")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_yticks(tick_indices)
        ax.set_yticklabels(tick_labels)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    if title:
        fig.suptitle(title)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        fig.tight_layout()

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def save_spectrogram(spec, spec1, path, sample_rate=16000, hop_length=160):

    a = _to_2d_numpy(spec)
    b = _to_2d_numpy(spec1)
    vmin = float(min(a.min(), b.min()))
    vmax = float(max(a.max(), b.max()))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, img, name in zip(axes, (a, b), ("После операции", "До операции")):
        im = librosa.display.specshow(
            img,
            sr=sample_rate,
            hop_length=hop_length,
            x_axis="time",
            y_axis="mel",
            cmap="magma",
            ax=ax,
            vmin=vmin,
            vmax=vmax,
        )

        ax.set_title(name)
    fig.subplots_adjust(right=0.88)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _logmel_to_waveform(
    logmel: torch.Tensor,
    hop_length: int = 160,
    n_mels: int = 80,
    griffin_lim_iters: int = 32,
) -> torch.Tensor:
    if logmel.dim() == 3:
        logmel = logmel.squeeze(0)  # [n_mels, T]

    n_fft = 400

    log_spec = logmel * 4.0 - 4.0
    mel_power = 10.0**log_spec  # [n_mels, T]

    filters_path = Path(__file__).parent.parent / "data" / "assets" / "mel_filters.npz"
    with np.load(filters_path, allow_pickle=False) as f:
        mel_fb = torch.from_numpy(f[f"mel_{n_mels}"]).float()  # [n_mels, n_stft]
    mel_fb_pinv = torch.linalg.pinv(mel_fb)  # [n_stft, n_mels]
    stft_power = torch.relu(mel_fb_pinv @ mel_power)  # [n_stft, T]

    griffin_lim = GriffinLim(
        n_fft=n_fft,
        hop_length=hop_length,
        n_iter=griffin_lim_iters,
        power=2.0,  # input is power spectrum (magnitude^2)
    )
    return griffin_lim(stft_power).unsqueeze(0)  # [1, T] for AudioEncoder
