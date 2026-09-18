"""Independent VMC Hamiltonians from the official TQS repository.

Adapted from yuanhangzhang98/transformer_quantum_state/Hamiltonian.py;
see LICENSE-TQS. Pauli coefficients, parameter ranges, bond ordering and
default symmetries are retained. Exact matrices and DMRG are outside this
training wrapper, so SciPy and TeNPy are not dependencies here.
"""

import torch

from .Hamiltonian_utils import generate_spin_idx
from .model_utils import compute_observable
from .symmetry import Symmetry1D, Symmetry2D


class Hamiltonian:
    """A sum of Pauli-string terms, in the original TQS convention."""

    def __init__(self):
        self.system_size = None
        self.n = None
        self.H = None
        self.symmetry = None
        self.n_dim = None

    def update_param(self, param):
        assert len(param) == len(self.H)
        for i, param_i in enumerate(param):
            self.H[i][1][:] = [param_i] * len(self.H[i][1])

    @torch.no_grad()
    def Eloc(self, samples, sample_weight, model, use_symmetry=True):
        """Local energies for samples shaped [n, batch]."""
        symmetry = self.symmetry if use_symmetry else None
        self.update_param(model.param)
        energy = 0
        for term in self.H:
            observables = compute_observable(
                model, samples, sample_weight, term,
                batch_mean=False, symmetry=symmetry,
            )
            for observable in observables:
                energy += observable.sum(dim=0)
        return energy


class Ising(Hamiltonian):
    """Original TQS 1D Ising model: -sum ZZ + h sum X."""

    def __init__(self, system_size, periodic=True):
        super().__init__()
        self.system_size = torch.tensor(system_size).reshape(-1)
        self.n_dim = len(self.system_size)
        self.n = self.system_size.prod()
        self.param_dim = 1
        self.param_range = torch.tensor([[0.5], [1.5]])
        self.J = -1
        self.h = 1
        self.periodic = periodic
        self.connections = generate_spin_idx(
            self.system_size, 'nearest_neighbor', periodic
        )
        self.external_field = generate_spin_idx(
            self.system_size, 'external_field', periodic
        )
        self.H = [(['ZZ'], [self.J], self.connections),
                  (['X'], [self.h], self.external_field)]
        assert self.n_dim == 1, '2D symmetry is not implemented yet'
        self.symmetry = Symmetry1D(self.n)
        self.symmetry.add_symmetry('reflection')
        self.symmetry.add_symmetry('spin_inversion')

    def update_param(self, param):
        self.H[1][1][0] = param


class XXZ(Hamiltonian):
    """Original TQS XXZ parameterization, with parameters [h, Delta]."""

    def __init__(self, system_size, periodic=True):
        super().__init__()
        self.system_size = torch.tensor(system_size).reshape(-1)
        self.n_dim = len(self.system_size)
        self.n = self.system_size.prod()
        self.param_dim = 2
        self.param_range = torch.tensor([[-2, 2], [2, 2]])
        self.J = 1
        self.h = 1
        self.Delta = 1
        self.periodic = periodic
        self.connections = generate_spin_idx(
            self.system_size, 'nearest_neighbor', periodic
        )
        self.external_field = generate_spin_idx(
            self.system_size, 'external_field', periodic
        )
        self.H = [(['XX', 'YY', 'ZZ'], [self.J, self.J, self.Delta],
                   self.connections),
                  (['X'], [self.h], self.external_field)]
        assert self.n_dim == 1, '2D symmetry is not implemented yet'
        self.symmetry = Symmetry1D(self.n)
        self.symmetry.add_symmetry('reflection')
        self.symmetry.add_symmetry('spin_inversion')
        self.symmetry.add_symmetry('U1')

    def update_param(self, param):
        self.H[0][1][2] = param[1]
        self.H[1][1][0] = param[0]


class XYZ(Hamiltonian):
    """Original TQS XYZ model, with parameters [h, Delta, gamma]."""

    def __init__(self, system_size, periodic=True):
        super().__init__()
        self.system_size = torch.tensor(system_size).reshape(-1)
        self.n_dim = len(self.system_size)
        self.n = self.system_size.prod()
        self.param_dim = 3
        self.param_range = torch.tensor([[0, -1, 0.2], [1, 1, 0.2]])
        self.h = 1
        self.Delta = 1
        self.gamma = 0
        self.periodic = periodic
        self.connections = generate_spin_idx(
            self.system_size, 'nearest_neighbor', periodic
        )
        self.external_field = generate_spin_idx(
            self.system_size, 'external_field', periodic
        )
        self.H = [(['XX', 'YY', 'ZZ'],
                   [1 + self.gamma, 1 - self.gamma, self.Delta],
                   self.connections),
                  (['Z'], [self.h], self.external_field)]

    def update_param(self, param):
        self.H[1][1][0] = param[0]
        self.H[0][1][2] = param[1]
        self.H[0][1][0] = 1 + param[2]
        self.H[0][1][1] = 1 - param[2]


class Heisenberg2D(Hamiltonian):
    """Original TQS 2D sign-transformed model: sum(-XX - YY + ZZ)."""

    def __init__(self, system_size, periodic=True):
        super().__init__()
        self.system_size = torch.tensor(system_size).reshape(-1)
        self.n_dim = len(self.system_size)
        assert self.n_dim == 2
        self.n = self.system_size.prod()
        self.param_dim = 0
        self.param_range = torch.zeros(2, 0)
        self.J = 1
        self.periodic = periodic
        self.connections = generate_spin_idx(
            self.system_size, 'nearest_neighbor', periodic
        )
        self.H = [(['XX', 'YY', 'ZZ'], [-self.J, -self.J, self.J],
                   self.connections)]
        self.symmetry = Symmetry2D(self.system_size[0], self.system_size[1])
        self.symmetry.add_symmetry('reflection_x')
        self.symmetry.add_symmetry('reflection_y')
        self.symmetry.add_symmetry('spin_inversion')
        self.symmetry.add_symmetry('U1')

    def update_param(self, param):
        pass


class J1J2(Hamiltonian):
    """Original TQS square-lattice J1-J2 model, with its three sign rules."""

    def __init__(self, system_size, periodic=True, sign_rule=0):
        super().__init__()
        self.system_size = torch.tensor(system_size).reshape(-1)
        self.n_dim = len(self.system_size)
        self.n = self.system_size.prod()
        assert self.n_dim == 2
        self.param_dim = 1
        self.param_range = torch.tensor([[0.5], [0.5]])
        self.J1 = 1
        self.J2 = 0.5
        self.periodic = periodic
        self.sign_rule = sign_rule
        self.J1_conn = generate_spin_idx(
            self.system_size, 'nearest_neighbor', periodic
        )
        self.J2_conn = generate_spin_idx(
            self.system_size, 'next_nearest_neighbor', periodic
        )
        self.n_J1_conn = len(self.J1_conn)
        self.n_J2_conn = len(self.J2_conn)
        self.n_conn = self.n_J1_conn + self.n_J2_conn

        if sign_rule == 0:
            coef = torch.cat([self.J1 * torch.ones(self.n_J1_conn),
                              self.J2 * torch.ones(self.n_J2_conn)])
            self.connections = torch.cat([self.J1_conn, self.J2_conn])
            self.H = [(['XX', 'YY', 'ZZ'], [coef] * 3, self.connections)]
        elif sign_rule == 1:
            coef_xy = torch.cat([-self.J1 * torch.ones(self.n_J1_conn),
                                 self.J2 * torch.ones(self.n_J2_conn)])
            coef_z = torch.cat([self.J1 * torch.ones(self.n_J1_conn),
                                self.J2 * torch.ones(self.n_J2_conn)])
            self.connections = torch.cat([self.J1_conn, self.J2_conn])
            self.H = [(['XX', 'YY', 'ZZ'], [coef_xy, coef_xy, coef_z],
                       self.connections)]
        elif sign_rule == 2:
            self.J1_conn_h = generate_spin_idx(
                self.system_size, 'nn_horizontal', periodic
            )
            self.J1_conn_v = generate_spin_idx(
                self.system_size, 'nn_vertical', periodic
            )
            self.connections = torch.cat(
                [self.J1_conn_h, self.J1_conn_v, self.J2_conn]
            )
            coef_xy = torch.cat(
                [self.J1 * torch.ones(len(self.J1_conn_h)),
                 -self.J1 * torch.ones(len(self.J1_conn_v)),
                 -self.J2 * torch.ones(self.n_J2_conn)]
            )
            coef_z = torch.cat([self.J1 * torch.ones(self.n_J1_conn),
                                self.J2 * torch.ones(self.n_J2_conn)])
            self.H = [(['XX', 'YY', 'ZZ'], [coef_xy, coef_xy, coef_z],
                       self.connections)]
        else:
            raise ValueError("sign_rule must be 0, 1, or 2")

        self.symmetry = Symmetry2D(self.system_size[0], self.system_size[1])
        self.symmetry.add_symmetry('spin_inversion')
        self.symmetry.add_symmetry('U1')

    def update_param(self, param):
        J1 = self.J1
        J2 = param
        if self.sign_rule == 0:
            coef = torch.cat([J1 * torch.ones(self.n_J1_conn),
                              J2 * torch.ones(self.n_J2_conn)])
            new_coef = [coef] * 3
        elif self.sign_rule == 1:
            coef_xy = torch.cat([-J1 * torch.ones(self.n_J1_conn),
                                 J2 * torch.ones(self.n_J2_conn)])
            coef_z = torch.cat([J1 * torch.ones(self.n_J1_conn),
                                J2 * torch.ones(self.n_J2_conn)])
            new_coef = [coef_xy, coef_xy, coef_z]
        elif self.sign_rule == 2:
            coef_xy = torch.cat(
                [J1 * torch.ones(len(self.J1_conn_h)),
                 -J1 * torch.ones(len(self.J1_conn_v)),
                 -J2 * torch.ones(self.n_J2_conn)]
            )
            coef_z = torch.cat([J1 * torch.ones(self.n_J1_conn),
                                J2 * torch.ones(self.n_J2_conn)])
            new_coef = [coef_xy, coef_xy, coef_z]
        else:
            raise ValueError(f'sign_rule {self.sign_rule} not supported')
        self.H[0][1][0:3] = new_coef
