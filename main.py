"""TQS's default Ising/Adam experiment using the independent VTNQS model.

Adapted from transformer_quantum_state/main.py; see LICENSE-TQS.
Run explicitly with: python -m VTNQS.main
"""

import numpy as np
import torch

from .Hamiltonian import Ising
from .model import TransformerModel
from .optimizer import Optimizer


def main():
    # Retain the upstream default-device convention used by all tensor factories.
    torch.set_default_tensor_type(
        torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor
    )

    system_sizes = np.arange(10, 41, 2).reshape(-1, 1)
    Hamiltonians = [Ising(size, periodic=False) for size in system_sizes]
    model = TransformerModel(
        system_sizes=system_sizes,
        param_dim=Hamiltonians[0].param_dim,
        embedding_size=32,
        n_head=8,
        n_hid=32,
        n_layers=8,
        dropout=0,
        minibatch=10000,
    )
    print('Number of parameters:', sum(p.numel() for p in model.parameters()))

    optimizer = Optimizer(model, Hamiltonians)
    optimizer.train(
        n_iter=100000,
        batch=1000000,
        max_unique=100,
        param_range=None,
        fine_tuning=False,
        ensemble_id=0,
        use_symmetry=True,
    )


if __name__ == '__main__':
    main()
