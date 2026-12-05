"""Pure-torch replacements for the torchaudio transforms this project needs
(MelSpectrogram, InverseMelScale, GriffinLim, MFCC). Ported from torchaudio
(BSD-2-Clause) so audio processing does not import torchaudio at all — that import
fails in the NGC devcontainer's torch build (CUDA version check in
torchaudio/__init__.py), and no published torchaudio wheel matches its CUDA build
anyway.

Only the default parameters actually used in this project (htk mel scale, no norm,
f_min=0) are implemented — this is not a drop-in replacement for the rest of
torchaudio's API.
"""

import math
from collections.abc import Callable

import torch
from torch import Tensor


def _hz_to_mel(freq: float) -> float:
    return 2595.0 * math.log10(1.0 + freq / 700.0)


def _mel_to_hz(mels: Tensor) -> Tensor:
    return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)


def _create_triangular_filterbank(all_freqs: Tensor, f_pts: Tensor) -> Tensor:
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    zero = torch.zeros(1)
    down_slopes = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    return torch.max(zero, torch.min(down_slopes, up_slopes))


def melscale_fbanks(
    n_freqs: int, f_min: float, f_max: float, n_mels: int, sample_rate: int
) -> Tensor:
    all_freqs = torch.linspace(0, sample_rate // 2, n_freqs)
    m_min = _hz_to_mel(f_min)
    m_max = _hz_to_mel(f_max)
    m_pts = torch.linspace(m_min, m_max, n_mels + 2)
    f_pts = _mel_to_hz(m_pts)
    return _create_triangular_filterbank(all_freqs, f_pts)


class Spectrogram(torch.nn.Module):
    def __init__(
        self,
        n_fft: int = 400,
        win_length: int | None = None,
        hop_length: int | None = None,
        power: float = 2.0,
        window_fn: Callable[..., Tensor] = torch.hann_window,
        center: bool = True,
    ) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length if win_length is not None else n_fft
        self.hop_length = hop_length if hop_length is not None else self.win_length // 2
        self.power = power
        self.center = center
        self.register_buffer("window", window_fn(self.win_length))

    def forward(self, waveform: Tensor) -> Tensor:
        shape = waveform.size()
        waveform = waveform.reshape(-1, shape[-1])
        spec = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=self.center,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        spec = spec.reshape(shape[:-1] + spec.shape[-2:])
        return spec.abs().pow(self.power)


class MelScale(torch.nn.Module):
    def __init__(
        self,
        n_mels: int = 128,
        sample_rate: int = 16000,
        f_min: float = 0.0,
        f_max: float | None = None,
        n_stft: int = 201,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        f_max = f_max if f_max is not None else float(sample_rate // 2)
        fb = melscale_fbanks(n_stft, f_min, f_max, n_mels, sample_rate)
        self.register_buffer("fb", fb)

    def forward(self, specgram: Tensor) -> Tensor:
        # (..., time, freq) dot (freq, n_mels) -> (..., n_mels, time)
        return torch.matmul(specgram.transpose(-1, -2), self.fb).transpose(-1, -2)


class MelSpectrogram(torch.nn.Module):
    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 400,
        win_length: int | None = None,
        hop_length: int | None = None,
        n_mels: int = 128,
        center: bool = True,
    ) -> None:
        super().__init__()
        self.spectrogram = Spectrogram(
            n_fft=n_fft, win_length=win_length, hop_length=hop_length, center=center
        )
        self.mel_scale = MelScale(n_mels, sample_rate, 0.0, None, n_fft // 2 + 1)

    def forward(self, waveform: Tensor) -> Tensor:
        return self.mel_scale(self.spectrogram(waveform))


class InverseMelScale(torch.nn.Module):
    def __init__(
        self,
        n_stft: int,
        n_mels: int = 128,
        sample_rate: int = 16000,
        f_min: float = 0.0,
        f_max: float | None = None,
        driver: str = "gels",
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.driver = driver
        f_max = f_max if f_max is not None else float(sample_rate // 2)
        fb = melscale_fbanks(n_stft, f_min, f_max, n_mels, sample_rate)
        self.register_buffer("fb", fb)

    def forward(self, melspec: Tensor) -> Tensor:
        shape = melspec.size()
        melspec = melspec.view(-1, shape[-2], shape[-1])
        freq, _n_mels = self.fb.size()
        if self.n_mels != shape[-2]:
            raise ValueError(f"Expected an input with {self.n_mels} mel bins. Found: {shape[-2]}")

        specgram = torch.relu(
            torch.linalg.lstsq(
                self.fb.transpose(-1, -2)[None], melspec, driver=self.driver
            ).solution
        )
        return specgram.view(shape[:-2] + (freq, shape[-1]))


def _complex_dtype(real_dtype: torch.dtype) -> torch.dtype:
    return torch.complex128 if real_dtype == torch.float64 else torch.complex64


class GriffinLim(torch.nn.Module):
    def __init__(
        self,
        n_fft: int = 400,
        n_iter: int = 32,
        win_length: int | None = None,
        hop_length: int | None = None,
        window_fn: Callable[..., Tensor] = torch.hann_window,
        power: float = 2.0,
        momentum: float = 0.99,
        length: int | None = None,
        rand_init: bool = True,
    ) -> None:
        super().__init__()
        if not (0 <= momentum < 1):
            raise ValueError(f"momentum must be in the range [0, 1). Found: {momentum}")
        self.n_fft = n_fft
        self.n_iter = n_iter
        self.win_length = win_length if win_length is not None else n_fft
        self.hop_length = hop_length if hop_length is not None else self.win_length // 2
        self.register_buffer("window", window_fn(self.win_length))
        self.power = power
        self.momentum = momentum
        self.length = length
        self.rand_init = rand_init

    def forward(self, specgram: Tensor) -> Tensor:
        momentum = self.momentum / (1 + self.momentum)

        shape = specgram.size()
        specgram = specgram.reshape([-1] + list(shape[-2:]))
        specgram = specgram.pow(1 / self.power)

        complex_dtype = _complex_dtype(specgram.dtype)
        if self.rand_init:
            angles = torch.rand(specgram.size(), dtype=complex_dtype, device=specgram.device)
        else:
            angles = torch.full(specgram.size(), 1, dtype=complex_dtype, device=specgram.device)

        tprev = torch.tensor(0.0, dtype=specgram.dtype, device=specgram.device)
        for _ in range(self.n_iter):
            inverse = torch.istft(
                specgram * angles,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                length=self.length,
            )
            rebuilt = torch.stft(
                input=inverse,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                win_length=self.win_length,
                window=self.window,
                center=True,
                pad_mode="reflect",
                normalized=False,
                onesided=True,
                return_complex=True,
            )
            angles = rebuilt
            if momentum:
                angles = angles - tprev.mul_(momentum)
            angles = angles.div(angles.abs().add(1e-16))
            tprev = rebuilt

        waveform = torch.istft(
            specgram * angles,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            length=self.length,
        )
        return waveform.reshape(shape[:-2] + waveform.shape[-1:])


def create_dct(n_mfcc: int, n_mels: int, norm: str | None) -> Tensor:
    if norm is not None and norm != "ortho":
        raise ValueError('norm must be either "ortho" or None')
    n = torch.arange(float(n_mels))
    k = torch.arange(float(n_mfcc)).unsqueeze(1)
    dct = torch.cos(math.pi / float(n_mels) * (n + 0.5) * k)
    if norm is None:
        dct *= 2.0
    else:
        dct[0] *= 1.0 / math.sqrt(2.0)
        dct *= math.sqrt(2.0 / float(n_mels))
    return dct.t()


class AmplitudeToDB(torch.nn.Module):
    def __init__(self, stype: str = "power", top_db: float | None = None) -> None:
        super().__init__()
        if top_db is not None and top_db < 0:
            raise ValueError("top_db must be positive value")
        self.top_db = top_db
        self.multiplier = 10.0 if stype == "power" else 20.0
        self.amin = 1e-10
        self.db_multiplier = math.log10(max(self.amin, 1.0))

    def forward(self, x: Tensor) -> Tensor:
        x_db = self.multiplier * torch.log10(torch.clamp(x, min=self.amin))
        x_db -= self.multiplier * self.db_multiplier

        if self.top_db is not None:
            shape = x_db.size()
            packed_channels = shape[-3] if x_db.dim() > 2 else 1
            x_db = x_db.reshape(-1, packed_channels, shape[-2], shape[-1])
            x_db = torch.max(x_db, (x_db.amax(dim=(-3, -2, -1)) - self.top_db).view(-1, 1, 1, 1))
            x_db = x_db.reshape(shape)

        return x_db


class MFCC(torch.nn.Module):
    def __init__(
        self,
        sample_rate: int = 16000,
        n_mfcc: int = 40,
        norm: str | None = "ortho",
        melkwargs: dict | None = None,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.norm = norm
        self.top_db = 80.0
        self.amplitude_to_DB = AmplitudeToDB("power", self.top_db)

        melkwargs = melkwargs or {}
        self.mel_spectrogram = MelSpectrogram(sample_rate=self.sample_rate, **melkwargs)

        if self.n_mfcc > self.mel_spectrogram.mel_scale.n_mels:
            raise ValueError("Cannot select more MFCC coefficients than # mel bins")
        dct_mat = create_dct(self.n_mfcc, self.mel_spectrogram.mel_scale.n_mels, self.norm)
        self.register_buffer("dct_mat", dct_mat)

    def forward(self, waveform: Tensor) -> Tensor:
        mel_specgram = self.mel_spectrogram(waveform)
        mel_specgram = self.amplitude_to_DB(mel_specgram)
        # (..., time, n_mels) dot (n_mels, n_mfcc) -> (..., n_mfcc, time)
        return torch.matmul(mel_specgram.transpose(-1, -2), self.dct_mat).transpose(-1, -2)
