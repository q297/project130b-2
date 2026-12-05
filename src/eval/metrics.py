import re
import tempfile

import jiwer
import librosa
import numpy as np
import soundfile as sf
import torch
from torch import Tensor

from src.audio_ops import MFCC, MelSpectrogram

SAMPLE_RATE = 16000


def normalize_text(text: str) -> str:
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def cer(reference: str, hypothesis: str) -> float:
    reference, hypothesis = normalize_text(reference), normalize_text(hypothesis)
    if not reference:
        return float(bool(hypothesis))
    return jiwer.cer(reference, hypothesis)


def _import_gigaam():
    """gigaam imports torchaudio only for transforms.MelSpectrogram; torchaudio is unavailable
    in the NGC container (see src/audio_ops.py), so a stub backed by audio_ops is injected
    for the import only: gigaam modules keep their own reference, and a stub left in
    sys.modules (no __spec__) breaks importlib.util.find_spec("torchaudio") in transformers"""
    import sys
    import types

    if "gigaam" in sys.modules:
        return sys.modules["gigaam"]
    stub = types.ModuleType("torchaudio")
    stub.transforms = types.SimpleNamespace(MelSpectrogram=MelSpectrogram)
    sys.modules["torchaudio"] = stub
    try:
        import gigaam
    finally:
        del sys.modules["torchaudio"]
    return gigaam


class GigaAMASR:
    """GigaAM ASR (salute-developers/GigaAM), no external LM: an LM would "correct"
    defective pronunciation to plausible words and hide the defects from CER"""

    def __init__(self, model_name: str, device: torch.device):
        gigaam = _import_gigaam()
        self.model = gigaam.load_model(model_name, fp16_encoder=device.type == "cuda", device=device)

    @torch.inference_mode()
    def transcribe(self, wavs: list[Tensor]) -> list[str]:
        # model.transcribe accepts only a file path (decoded via ffmpeg)
        texts = []
        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/utt.wav"
            for w in wavs:
                sf.write(path, w.float().clamp(-1, 1).numpy(), SAMPLE_RATE)
                texts.append(self.model.transcribe(path).text)
        return [t.strip() for t in texts]


class SpeakerEmbedder:
    def __init__(self, model_name: str, device: torch.device):
        from transformers import AutoFeatureExtractor, WavLMForXVector

        self.device = device
        self.extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = WavLMForXVector.from_pretrained(model_name).eval().to(device)

    @torch.inference_mode()
    def embed(self, wav: Tensor, min_samples: int = SAMPLE_RATE) -> Tensor:
        if wav.shape[-1] < min_samples:
            wav = wav.repeat(min_samples // wav.shape[-1] + 1)[:min_samples]
        inputs = self.extractor(wav.numpy(), sampling_rate=SAMPLE_RATE, return_tensors="pt")
        emb = self.model(input_values=inputs.input_values.to(self.device)).embeddings
        return torch.nn.functional.normalize(emb.squeeze(0), dim=-1).cpu()


def speaker_similarity(emb: Tensor, reference_embs: Tensor) -> float:
    """Cosine similarity to the centroid of the reference speaker embeddings"""
    centroid = torch.nn.functional.normalize(reference_embs.mean(dim=0), dim=-1)
    return float(emb @ centroid)


_mfcc = MFCC(
    sample_rate=SAMPLE_RATE,
    n_mfcc=25,
    melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 40},
)


def mcd_dtw(wav: Tensor, reference: Tensor) -> float:
    """Mel-cepstral distortion (dB) on DTW-aligned MFCCs, c0 (energy) excluded.
    MFCC-based approximation of MCD, comparable only within this project.
    MFCCs are computed from dB-scaled mels, so the usual 10/ln(10) factor is already applied"""
    a = _mfcc(wav.float())[1:].numpy()  # [n_mfcc-1, N]
    b = _mfcc(reference.float())[1:].numpy()
    acc, path = librosa.sequence.dtw(X=a, Y=b, metric="euclidean", backtrack=True)
    return float(np.sqrt(2.0) * acc[-1, -1] / max(len(path), 1))
