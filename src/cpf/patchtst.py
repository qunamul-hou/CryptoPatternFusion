"""Small PatchTST-style classifier: channel-independent patches and shared attention.

Reference: https://arxiv.org/abs/2211.14730 (ICLR 2023).
This local adaptation uses LayerNorm, mean patch pooling and a five-channel
classification head; it is not a reproduction of the paper's forecasting results.
"""
import torch
from torch import nn


class PatchTST(nn.Module):
    def __init__(self, classes, patch_len=12, stride=12, d_model=32, n_heads=4,
                 n_layers=2, d_ff=64, dropout=0.1):
        super().__init__()
        dimensions = (classes, patch_len, stride, d_model, n_heads, n_layers, d_ff)
        if (any(type(value) is not int or value < 1 for value in dimensions)
                or patch_len > 96 or stride > patch_len or (96-patch_len) % stride
                or d_model % n_heads or not 0 <= dropout < 1):
            raise ValueError('Invalid PatchTST dimensions, coverage or dropout')
        self.patch_len, self.stride = patch_len, stride
        self.patch_count = 1 + (96-patch_len)//stride
        self.projection = nn.Linear(patch_len, d_model)
        self.position = nn.Parameter(torch.empty(1, self.patch_count, d_model))
        nn.init.normal_(self.position, std=0.02)
        self.dropout = nn.Dropout(dropout)
        # Construct separately so layers have independently initialized weights.
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout,
                                       activation='gelu', batch_first=True, norm_first=True)
            for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(5*d_model, classes)

    def encode(self, values, patch_mask=None):
        if values.ndim != 3 or values.shape[1:] != (5, 96):
            raise ValueError('PatchTST expects [batch, 5, 96] completed OHLCV')
        batch = values.shape[0]
        patches = values.unfold(-1, self.patch_len, self.stride)
        if patch_mask is not None:
            if patch_mask.dtype != torch.bool or patch_mask.shape != patches.shape[:-1]:
                raise ValueError('Expected boolean [batch, 5, patch_count] mask')
            patches = patches.masked_fill(patch_mask.unsqueeze(-1), 0.)
        hidden = self.projection(patches).reshape(batch*5, self.patch_count, -1)
        hidden = self.dropout(hidden + self.position)
        # All tokens belong to the completed historical window; no future bars enter.
        for layer in self.layers:
            hidden = layer(hidden)
        return self.norm(hidden).reshape(batch, 5, self.patch_count, -1)

    def forward(self, values):
        pooled = self.encode(values).mean(dim=2).flatten(start_dim=1)
        return self.head(self.dropout(pooled))
