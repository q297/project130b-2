import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.models.conversion_head import ConvBlock


class UnitHead(nn.Module):
    """WavLM audio features pre operation (50 frames/s) -> pre-operative unit logits"""

    def __init__(
        self,
        n_input_layers: int,
        n_units: int,
        feat_dim: int = 768,
        d_model: int = 256,
        n_conv: int = 3,
        n_transformer: int = 4,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(n_input_layers))
        self.feat_norm = nn.LayerNorm(feat_dim)
        self.feat_proj = nn.Linear(feat_dim, d_model)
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
        self.out = nn.Linear(d_model, n_units)

    def forward(self, feats: Tensor, mask: Tensor | None = None) -> Tensor:
        """feats [B, L, N, D], mask [B, N] -> logits [B, N, n_units]"""
        w = torch.softmax(self.layer_weights, dim=0)
        x = (w[None, :, None, None] * feats.float()).sum(dim=1)  # [B, N, D]
        x = self.feat_proj(self.feat_norm(x)).transpose(1, 2)  # [B, d, N]
        x = self.convs(x).transpose(1, 2)  # [B, N, d]
        padding_mask = ~mask if mask is not None else None
        x = self.transformer(x, src_key_padding_mask=padding_mask)
        return self.out(self.out_norm(x))


class UnitDecoder(nn.Module):
    """Units (50 frames/s) + voice vector -> LogMel (100 frames/s)"""

    def __init__(
        self,
        n_units: int,
        n_mels: int = 128,
        spk_dim: int = 512,
        d_model: int = 256,
        n_conv: int = 3,
        n_transformer: int = 4,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.unit_emb = nn.Embedding(n_units, d_model)
        self.spk_proj = nn.Linear(spk_dim, d_model)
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

    def forward(
        self, units: Tensor, spk: Tensor, n_frames: int, mask: Tensor | None = None
    ) -> Tensor:
        """units [B, N], spk [B, spk_dim], mask [B, n_frames] -> [B, n_mels, n_frames]"""
        x = self.unit_emb(units) + self.spk_proj(spk)[:, None, :]  # [B, N, d]
        x = x.transpose(1, 2).repeat_interleave(2, dim=-1)  # [B, d, 2N]
        if x.shape[-1] < n_frames:
            x = F.pad(x, (0, n_frames - x.shape[-1]), mode="replicate")
        x = self.convs(x[..., :n_frames]).transpose(1, 2)  # [B, T, d]
        padding_mask = ~mask if mask is not None else None
        x = self.transformer(x, src_key_padding_mask=padding_mask)
        return self.out(self.out_norm(x)).transpose(1, 2)
