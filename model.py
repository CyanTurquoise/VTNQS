"""Vicinity TQS: the official TQS model with causal spatial linear attention.

Adapted from yuanhangzhang98/transformer_quantum_state/model.py.
Original author: Yuanhang Zhang (2022). See LICENSE-TQS.
Modified: independent local modules and spatial-attention geometry plumbing;
inclusive cumulative attention replaces the original dense causal mask.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .pos_encoding import TQSPositionalEncoding1D, TQSPositionalEncoding2D
from .transformer_layer import TransformerEncoder, TransformerEncoderLayer


class TransformerModel(nn.Module):
    """TQS input/output interface with VVT-derived causal attention.

    spins: [number_of_supplied_spins, batch].
    Returns [log_probabilities, doubled_phase], each shaped
    [number_of_supplied_spins + 1, batch, phys_dim]. With compute_phase=False,
    returns only [log_probabilities], as in the original TQS.
    """

    def __init__(self, system_sizes, param_dim, embedding_size, n_head, n_hid,
                 n_layers, phys_dim=2, dropout=0.5, minibatch=None):
        super().__init__()
        self.system_sizes = torch.tensor(system_sizes, dtype=torch.int64)
        assert len(self.system_sizes.shape) == 2
        self.n = self.system_sizes.prod(dim=1)
        self.n_size, self.n_dim = self.system_sizes.shape

        self.size_idx = None
        self.system_size = None
        self.param = None
        self.prefix = None
        self.param_dim = param_dim
        self.phys_dim = phys_dim

        # Features: spin one-hot, log sizes, parity, mask token, parameters.
        self.input_dim = phys_dim + self.n_dim + 2 + param_dim
        # Sequence: size tokens, Hamiltonian-parameter tokens, spin tokens.
        self.seq_prefix_len = self.n_dim + param_dim
        self.param_range = None
        self.n_head = n_head
        self.n_hid = n_hid
        self.n_layers = n_layers
        self.dropout = dropout
        self.minibatch = minibatch

        pos_encoder = (TQSPositionalEncoding1D if self.n_dim == 1
                       else TQSPositionalEncoding2D)
        self.pos_encoder = pos_encoder(
            embedding_size, self.seq_prefix_len, dropout=dropout
        )
        encoder_layer = TransformerEncoderLayer(
            embedding_size, n_head, n_hid, dropout
        )
        self.transformer_encoder = TransformerEncoder(encoder_layer, n_layers)
        self.encoder = nn.Linear(self.input_dim, embedding_size)
        self.embedding_size = embedding_size
        self.amp_head = nn.Linear(embedding_size, phys_dim)
        self.phase_head = nn.Linear(embedding_size, phys_dim)
        self.init_weights()

    def set_param(self, system_size=None, param=None):
        self.size_idx = torch.randint(self.n_size, [])
        if system_size is None:
            self.system_size = self.system_sizes[self.size_idx]
        else:
            self.system_size = system_size
            self.size_idx = None
        if param is None:
            self.param = self.param_range[0] + torch.rand(self.param_dim) * (
                self.param_range[1] - self.param_range[0]
            )
        else:
            self.param = param
        self.prefix = self.init_seq()

    def init_seq(self):
        system_size = self.system_size
        param = self.param
        parity = (system_size % 2).to(torch.get_default_dtype())
        size_input = torch.diag(system_size.log())
        init = torch.zeros(self.seq_prefix_len, 1, self.input_dim)
        init[:self.n_dim, :, self.phys_dim:self.phys_dim + self.n_dim] = (
            size_input.unsqueeze(1)
        )
        init[:self.n_dim, :, self.phys_dim + self.n_dim] = parity.unsqueeze(1)
        param_offset = self.phys_dim + self.n_dim + 2
        for i in range(self.param_dim):
            init[self.n_dim + i, :, param_offset + i] += param[i]
        return init

    def wrap_spins(self, spins):
        """Prepend conditioning to spins shaped [n, batch], as in TQS."""
        prefix = self.prefix
        prefix_len, _, input_dim = prefix.shape
        n, batch = spins.shape
        src = torch.zeros(prefix_len + n, batch, input_dim)
        src[:prefix_len] = prefix
        src[prefix_len:, :, :self.phys_dim] = F.one_hot(
            spins.to(torch.int64), num_classes=self.phys_dim
        )
        return src

    def init_weights(self):
        initrange = 0.1
        nn.init.uniform_(self.encoder.weight, -initrange, initrange)
        nn.init.zeros_(self.encoder.bias)
        nn.init.uniform_(self.amp_head.weight, -initrange, initrange)
        nn.init.zeros_(self.amp_head.bias)
        nn.init.uniform_(self.phase_head.weight, -initrange, initrange)
        nn.init.zeros_(self.phase_head.bias)

    @staticmethod
    def softsign(x):
        """Original TQS phase-head transformation; returns doubled phase."""
        return 2 * np.pi * (1 + x / (1 + x.abs()))

    def forward(self, spins, compute_phase=True):
        src = self.wrap_spins(spins)
        system_size = src[
            :self.n_dim, 0, self.phys_dim:self.phys_dim + self.n_dim
        ].diag()
        system_size = system_size.exp().round().to(torch.int64)

        result = []
        if self.minibatch is None:
            src = self.encoder(src) * math.sqrt(self.embedding_size)
            src = self.pos_encoder(src, system_size)
            output = self.transformer_encoder(
                src, system_size, self.seq_prefix_len
            )
            psi_output = output[self.seq_prefix_len - 1:]
            amp = F.log_softmax(self.amp_head(psi_output), dim=-1)
            result.append(amp)
            if compute_phase:
                phase = self.softsign(self.phase_head(psi_output))
                result.append(phase)
        else:
            batch = src.shape[1]
            minibatch = self.minibatch
            repeat = int(np.ceil(batch / minibatch))
            amp = []
            phase = []
            for i in range(repeat):
                src_i = src[:, i * minibatch:(i + 1) * minibatch]
                src_i = self.encoder(src_i) * math.sqrt(self.embedding_size)
                src_i = self.pos_encoder(src_i, system_size)
                output_i = self.transformer_encoder(
                    src_i, system_size, self.seq_prefix_len
                )
                psi_output = output_i[self.seq_prefix_len - 1:]
                amp_i = F.log_softmax(self.amp_head(psi_output), dim=-1)
                amp.append(amp_i)
                if compute_phase:
                    phase_i = self.softsign(self.phase_head(psi_output))
                    phase.append(phase_i)
            result.append(torch.cat(amp, dim=1))
            if compute_phase:
                result.append(torch.cat(phase, dim=1))
        return result
