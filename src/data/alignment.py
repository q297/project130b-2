"""DTW-alignment of pre- and post-processed features (WavLM, LogMel)"""

import librosa
import numpy as np
import torch
from torch import Tensor

SAMPLE_RATE = 16000
MEL_HOP = 160
WAVLM_HOP = 320


class WavLMFeaturizer:
    """Frozen WavLM (transformers), returns hidden states of selected layers"""

    def __init__(self, model_name: str, device: torch.device, layers: list[int]):
        from transformers import AutoFeatureExtractor, WavLMModel

        self.device = device
        self.layers = list(layers)
        self.dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.extractor = AutoFeatureExtractor.from_pretrained(model_name)
        self.model = WavLMModel.from_pretrained(model_name, dtype=self.dtype).eval().to(device)

    @torch.inference_mode()
    def __call__(self, wav: Tensor) -> Tensor:
        """[T] waveform 16 kHz -> [n_layers, N, 768] (float16, CPU)"""
        inputs = self.extractor(wav.numpy(), sampling_rate=SAMPLE_RATE, return_tensors="pt")
        values = inputs.input_values.to(self.device, dtype=self.dtype)
        hidden = self.model(values, output_hidden_states=True).hidden_states
        return torch.stack([hidden[i][0] for i in self.layers]).half().cpu()


def dtw_mapping(src_feats: Tensor, tgt_feats: Tensor) -> tuple[np.ndarray, float]:
    """
    Args:
        src_feats (Tensor): [Frame0, D]
        tgt_feats (Tensor): [Frame1, D]

    Returns:
        tuple[np.ndarray, float]: Returns a monotonic array of length N and the average
    cosine distance along the path (an alignment quality metric)
    """
    src = src_feats.float().numpy().T  # librosa waiting [D, Frame]
    tgt = tgt_feats.float().numpy().T
    acc, path = librosa.sequence.dtw(X=src, Y=tgt, metric="cosine", backtrack=True)
    frame = src.shape[1]
    sums = np.zeros(frame)
    counts = np.zeros(frame)
    np.add.at(sums, path[:, 0], path[:, 1])
    np.add.at(counts, path[:, 0], 1)
    return sums / np.maximum(counts, 1), float(acc[-1, -1] / len(path))


def warp_mel(tgt_mel: Tensor, mapping: np.ndarray, n_src_frames: int) -> Tensor:
    """
    Warps the target LogMel spectrogram to the source frame scale

    Args:
        tgt_mel (Tensor): Target LogMel spectrogram [n_mels, M_mel]
        mapping (np.ndarray): DTW mapping from source to target frames
        n_src_frames (int): Number of frames in the source

    Returns:
        Tensor: Warped target LogMel spectrogram
    """
    ratio = WAVLM_HOP // MEL_HOP
    src_pos = np.arange(n_src_frames) / ratio  # WavLM frame position/index
    tgt_pos = np.interp(src_pos, np.arange(len(mapping)), mapping) * ratio
    idx = np.clip(np.rint(tgt_pos).astype(np.int64), 0, tgt_mel.shape[-1] - 1)
    return tgt_mel[:, torch.from_numpy(idx)]
