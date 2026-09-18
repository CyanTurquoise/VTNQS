"""Independent implementation of TQS's original positional encodings.

Source: yuanhangzhang98/transformer_quantum_state/pos_encoding.py.
The encoding formulas and learned conditioning-position embeddings are kept.
The 1D prefix is concatenated during forward so optimizer updates and
checkpoint loading are reflected in the actual positional encoding.
See LICENSE-TQS.
"""

import math

import numpy as np
import torch
import torch.nn as nn


class TQSPositionalEncoding1D(nn.Module):
    """Learned prefix positions followed by fixed sinusoidal spin positions."""

    def __init__(self, d_model, param_dim, max_len=500, dropout=0):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.param_embedding = nn.Parameter(
            torch.empty(param_dim, 1, d_model).normal_(std=0.02)
        )

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(
            0, max_len, dtype=torch.get_default_dtype()
        ).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.get_default_dtype())
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)
        self.pe = pe

    def forward(self, x, system_size=None):
        pe = torch.cat([self.param_embedding, self.pe], dim=0)
        x = x + pe[:x.size(0)]
        return self.dropout(x)


class TQSPositionalEncoding2D(nn.Module):
    """TQS row/column sinusoidal encoding with learned prefix positions."""

    def __init__(self, d_model, param_dim, max_system_size=None, dropout=0):
        super().__init__()
        if max_system_size is None:
            max_system_size = [50, 50]
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model
        max_system_size = np.array(max_system_size).reshape(-1)
        self.max_system_size = max_system_size
        self.param_embedding = nn.Parameter(
            torch.empty(param_dim, 1, d_model).normal_(std=0.02)
        )
        assert len(max_system_size) == 2

        x, y = max_system_size
        channels = int(np.ceil(d_model / 4) * 2)
        div_term = torch.exp(
            torch.arange(0, channels, 2, dtype=torch.get_default_dtype())
            * (-math.log(10000.0) / channels)
        )
        pos_x = torch.arange(x, dtype=div_term.dtype).unsqueeze(1)
        pos_y = torch.arange(y, dtype=div_term.dtype).unsqueeze(1)
        sin_inp_x = pos_x * div_term
        sin_inp_y = pos_y * div_term
        emb_x = torch.zeros(x, channels)
        emb_y = torch.zeros(y, channels)
        emb_x[:, 0::2] = sin_inp_x.sin()
        emb_x[:, 1::2] = sin_inp_x.cos()
        emb_y[:, 0::2] = sin_inp_y.sin()
        emb_y[:, 1::2] = sin_inp_y.cos()
        pe = torch.zeros((x, y, 2 * channels))
        pe[:, :, :channels] = emb_x.unsqueeze(1)
        pe[:, :, channels:] = emb_y
        pe = pe[:, :, :d_model]
        self.pe = pe.unsqueeze(2)

    def forward(self, x, system_size=None):
        if system_size is None:
            system_size = self.max_system_size
        pe = self.pe[:system_size[0], :system_size[1]].reshape(
            -1, 1, self.d_model
        )
        pe = torch.cat([self.param_embedding, pe], dim=0)
        x = x + pe[:x.size(0)]
        return self.dropout(x)
