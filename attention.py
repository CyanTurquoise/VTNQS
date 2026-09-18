"""Causal adaptation of the official VVT spatial linear attention.

Source: OpenNLPLab/Vicinity-Vision-Transformer, classification/vvt.py.
Modified for TQS: full-width projections, inclusive prefix sums, target-site
queries, and a separate coordinate-free feature block for conditioning keys.
The VVT feature-reduction, spatial-reduction and global SE branches are omitted.
See LICENSE-VVT for the upstream Apache-2.0 license.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class VicinityAttention(nn.Module):
    """Sequence-first causal self-attention for a 1D chain or a 2D grid.

    Input and output: [sequence, batch, embedding]. Property tokens precede
    the physical spins. The last property token predicts the first spin;
    the token containing spin i predicts spin i+1.
    """

    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.head_dim = embed_dim // num_heads

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.clip = True
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def abs_clamp(self, tensor):
        # Same magnitude bounds as the official VVT attention.
        return tensor.abs().clamp(1e-4, 10000) * tensor.sign()

    def get_index(self, length, system_size, reference):
        """Use the full system size, even when only a prefix is supplied."""
        index = torch.arange(length, device=reference.device)
        if len(system_size) == 1:
            angle = (math.pi / 2) * index.to(reference.dtype) / system_size[0]
            return angle.cos(), angle.sin()

        height, width = system_size
        row = index // width
        column = index % width
        a = (math.pi / 2) * row.to(reference.dtype) / height
        b = (math.pi / 2) * column.to(reference.dtype) / width
        return a.cos(), a.sin(), b.cos(), b.sin()

    def forward(self, query, system_size, prefix_len):
        seq_len, batch, _ = query.shape
        shape = (seq_len, batch, self.num_heads, self.head_dim)
        q = F.relu(self.q_proj(query).reshape(shape))
        k = F.relu(self.k_proj(query).reshape(shape))
        v = self.v_proj(query).reshape(shape)

        spin_count = seq_len - prefix_len
        # Query rows prefix_len-1 onward predict sites 0, ..., spin_count.
        # For a complete configuration, the final (unused) prediction is
        # assigned the next algebraic coordinate; no lattice lookup is made.
        factors = self.get_index(spin_count + 1, system_size, q)
        spatial_dim = len(factors) * self.head_dim

        q_spatial = torch.cat(
            [q[prefix_len - 1:] * factor[:, None, None, None]
             for factor in factors],
            dim=-1,
        )
        k_spatial = torch.cat(
            [k[prefix_len:] * factor[:spin_count, None, None, None]
             for factor in factors],
            dim=-1,
        )

        q_spatial = torch.cat(
            [q.new_zeros(prefix_len - 1, batch, self.num_heads, spatial_dim),
             q_spatial],
            dim=0,
        )
        k_spatial = torch.cat(
            [k.new_zeros(prefix_len, batch, self.num_heads, spatial_dim),
             k_spatial],
            dim=0,
        )

        # Coordinate-free block: only property keys contribute here.
        # A query/property pair therefore has spatial factor exactly 1.
        k_properties = torch.cat(
            [k[:prefix_len], k.new_zeros(spin_count, batch,
                                         self.num_heads, self.head_dim)],
            dim=0,
        )
        q_features = torch.cat([q, q_spatial], dim=-1)
        k_features = torch.cat([k_properties, k_spatial], dim=-1)

        # Inclusive causal summaries: position t contains keys j <= t.
        # [T, B, heads, feature_dim, head_dim]; no T x T attention matrix.
        kv = (k_features.unsqueeze(-1) * v.unsqueeze(-2)).cumsum(dim=0)
        if self.clip:
            kv = self.abs_clamp(kv)

        k_sum = k_features.cumsum(dim=0)
        z = 1 / ((q_features * k_sum).sum(dim=-1) + 1e-4)
        if self.clip:
            z = self.abs_clamp(z)

        output = torch.matmul(q_features.unsqueeze(-2), kv).squeeze(-2)
        if self.clip:
            output = self.abs_clamp(output)
        output = output * z.unsqueeze(-1)
        if self.clip:
            output = self.abs_clamp(output)

        output = self.out_proj(output.reshape(seq_len, batch, self.embed_dim))
        if self.clip:
            output = self.abs_clamp(output)
        return output
