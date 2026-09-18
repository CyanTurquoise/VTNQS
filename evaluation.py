"""TQS energy and magnetization evaluation; see LICENSE-TQS.

Adapted from transformer_quantum_state/evaluation.py. Sampling and scoring
use the same optional symmetry and fixed-magnetization policy.
"""

import torch

from .model_utils import sample, compute_observable


@torch.no_grad()
def compute_E_sample(model, system_size, param, H, batch=10000,
                     max_unique=1000, use_symmetry=True):
    model.set_param(system_size, param)
    symmetry = H.symmetry if use_symmetry else None
    samples, sample_weight = sample(model, batch, max_unique, symmetry)
    energy = H.Eloc(samples, sample_weight, model, use_symmetry)
    return (energy * sample_weight).sum()


@torch.no_grad()
def compute_magnetization(model, system_size, param, batch=10000,
                          max_unique=1000, symmetry=None):
    model.set_param(system_size, param)
    samples, sample_weight = sample(model, batch, max_unique, symmetry)
    n = system_size.prod()
    observable = (['X', 'Y', 'Z'], [1, 1, 1], torch.arange(n).reshape(n, 1))
    magnetization = compute_observable(
        model, samples, sample_weight, observable,
        batch_mean=True, symmetry=symmetry,
    )
    return torch.stack([component.mean() for component in magnetization])
