"""TQS's post-norm transformer backbone with vicinity self-attention.

Adapted from transformer_quantum_state/custom_transformer_layer.py and its
active PyTorch TransformerEncoderLayer configuration. Only the self-attention
operator and the geometry arguments are changed. See LICENSE-TQS.
"""

import copy

import torch.nn as nn
import torch.nn.functional as F

from .attention import VicinityAttention


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.self_attn = VicinityAttention(d_model, nhead)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.relu

    def forward(self, src, system_size, prefix_len):
        x = self.norm1(src + self._sa_block(src, system_size, prefix_len))
        x = self.norm2(x + self._ff_block(x))
        return x

    def _sa_block(self, x, system_size, prefix_len):
        return self.dropout1(self.self_attn(x, system_size, prefix_len))

    def _ff_block(self, x):
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)


class TransformerEncoder(nn.Module):
    """The original cloned-layer stack, passing geometry into each layer."""

    def __init__(self, encoder_layer, num_layers):
        super().__init__()
        self.layers = nn.ModuleList(
            [copy.deepcopy(encoder_layer) for _ in range(num_layers)]
        )
        self.num_layers = num_layers

    def forward(self, src, system_size, prefix_len):
        output = src
        for layer in self.layers:
            output = layer(output, system_size, prefix_len)
        return output
