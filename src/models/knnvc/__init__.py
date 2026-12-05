"""kNN-VC (Baas, van Niekerk, Kamper, 2023): WavLM-Large L6 features -> kNN -> HiFi-GAN.

`wavlm/` and `hifigan/` are vendored unchanged from https://github.com/bshall/knn-vc (MIT,
see LICENSE); the matcher is rewritten here without torchaudio.
"""

from .knnvc import KNNVC, load_audio

__all__ = ["KNNVC", "load_audio"]
