"""Check the TKAN-convention local energy against an explicit spin-half matrix."""

import numpy as np
import torch

from VTNQS import TransformerModel
from VTNQS.benchmark_heisenberg import SquareHeisenberg
from VTNQS.model_utils import compute_psi

torch.set_default_dtype(torch.float64)
torch.manual_seed(101)
model = TransformerModel([[2, 2]], 0, 32, 8, 32, 2, dropout=0, minibatch=None)
model.set_param(torch.tensor([2, 2]), torch.empty(0))
H = SquareHeisenberg(2)
spins = ((torch.arange(16)[:, None] >> torch.arange(3, -1, -1)) & 1).T
pauli = [np.array([[0, 1], [1, 0]], complex),
         np.array([[0, -1j], [1j, 0]], complex),
         np.diag([1, -1]).astype(complex)]
matrix = np.zeros((16, 16), complex)
for left, right in H.bonds.tolist():
    for operator in pauli:
        term = np.ones((1, 1), complex)
        for site in range(4):
            term = np.kron(term, operator / 2 if site in (left, right) else np.eye(2))
        matrix += term
with torch.no_grad():
    logp, phase = compute_psi(model, spins)
    psi = ((logp + 1j * phase) / 2).exp().numpy()
    expected = (matrix @ psi) / psi
    actual = H(model, spins).numpy()
error = float(np.max(np.abs(actual - expected)))
assert error < 1e-10, error
print(f'Spin-half periodic Heisenberg local-energy error: {error:.3e}')
