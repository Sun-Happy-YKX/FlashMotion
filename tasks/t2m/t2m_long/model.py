from __future__ import annotations

import torch
from torch import nn

from model.model import DanceDecoder


class OneShotT2MDecoder(nn.Module):
    """Bidirectional selective Mamba backbone with frame-wise text conditioning."""

    def __init__(
        self,
        motion_dim: int = 263,
        text_dim: int = 4096,
        latent_dim: int = 512,
        dropout: float = 0.1,
        cross_modal_fusion: str = "adain",
        condition_selection: bool = True,
        direction_fusion: str = "sum",
    ):
        super().__init__()
        self.decoder = DanceDecoder(
            nfeats=motion_dim,
            seq_len=200,
            latent_dim=latent_dim,
            ff_size=1024,
            num_layers=8,
            num_heads=8,
            dropout=dropout,
            cond_feature_dim=text_dim,
            num_genres=1,
            cross_modal_fusion=cross_modal_fusion,
            condition_selection=condition_selection,
            direction_fusion=direction_fusion,
        )
        self.decoder.null_cond_embed.requires_grad_(False)
        for layer in self.decoder.musiclayerstack:
            layer.film.requires_grad_(False)

    def forward(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
        mask: torch.Tensor,
        time: torch.Tensor,
        interval: torch.Tensor,
    ) -> torch.Tensor:
        valid = mask[..., None].to(dtype=x.dtype)
        x = x * valid
        condition = condition.to(dtype=x.dtype) * valid
        genre = torch.zeros(x.shape[0], device=x.device, dtype=torch.long)
        output = self.decoder(
            x,
            condition,
            genre,
            time,
            interval,
            mask=mask,
        )
        return output * valid

    def infer_pred(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
        mask: torch.Tensor,
        time: torch.Tensor,
        interval: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward(x, condition, mask, time, interval)
