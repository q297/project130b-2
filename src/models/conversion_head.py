import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dropout: float):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2)
        self.norm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:  # [B, C, T]
        y = F.gelu(self.conv(x))
        y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        return x + self.dropout(y)


class ConversionHead(nn.Module):
    def __init__(
        self,
        n_input_layers: int,
        feat_dim: int = 768,
        n_mels: int = 128,
        d_model: int = 256,
        n_conv: int = 3,
        n_transformer: int = 4,
        n_heads: int = 4,
        dropout: float = 0.1,
        use_after_mel: bool = True,
        residual: bool = False,
    ):
        super().__init__()
        self.use_after_mel = use_after_mel
        self.residual = residual

        self.layer_weights = nn.Parameter(torch.zeros(n_input_layers))
        self.feat_norm = nn.LayerNorm(feat_dim)
        self.feat_proj = nn.Linear(feat_dim, d_model)
        if use_after_mel:
            self.mel_proj = nn.Conv1d(n_mels, d_model, kernel_size=3, padding=1)
        self.convs = nn.Sequential(*[ConvBlock(d_model, 5, dropout) for _ in range(n_conv)])
        layer = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, n_transformer, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, n_mels)

    def forward(self, feats: Tensor, after_mel: Tensor, mask: Tensor | None = None) -> Tensor:
        """feats [B, L, N, D] (50 frame/s), after_mel [B, n_mels, T] (100 frame/s), mask [B, T]"""
        n_frames = after_mel.shape[-1]
        w = torch.softmax(self.layer_weights, dim=0)
        x = (w[None, :, None, None] * feats.float()).sum(dim=1)  # [B, N, D]
        x = self.feat_proj(self.feat_norm(x)).transpose(1, 2)  # [B, d, N]
        x = x.repeat_interleave(2, dim=-1)
        x = F.pad(x, (0, max(0, n_frames - x.shape[-1])))[..., :n_frames]  # [B, d, T]

        if self.use_after_mel:
            x = x + self.mel_proj(after_mel)
        x = self.convs(x).transpose(1, 2)  # [B, T, d]
        padding_mask = ~mask if mask is not None else None
        x = self.transformer(x, src_key_padding_mask=padding_mask)
        y = self.out(self.out_norm(x)).transpose(1, 2)  # [B, n_mels, T]
        return y + after_mel if self.residual else y


def masked_losses(pred: Tensor, target: Tensor, mask: Tensor) -> dict[str, Tensor]:
    """L1 loss on Log-Mel spectrograms and L1 loss on the difference between adjacent frames"""
    m = mask[:, None, :].float()
    denom = m.sum() * pred.shape[1]
    l1 = ((pred - target).abs() * m).sum() / denom.clamp_min(1)

    dm = m[..., 1:] * m[..., :-1]
    d_pred = pred[..., 1:] - pred[..., :-1]
    d_target = target[..., 1:] - target[..., :-1]
    delta = ((d_pred - d_target).abs() * dm).sum() / (dm.sum() * pred.shape[1]).clamp_min(1)
    return {"l1": l1, "delta": delta}
