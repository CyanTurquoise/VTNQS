"""TQS autoregressive sampling, wavefunction scoring and VMC estimators.

Adapted from yuanhangzhang98/transformer_quantum_state/model_utils.py;
see LICENSE-TQS. The inclusive next-spin convention and doubled phase are
preserved. Fixed-magnetization conditionals are normalized identically in
sampling and scoring. Weighted observables use the sum of normalized weights.
"""

import torch
from torch.distributions.binomial import Binomial


def _conditionals(model, spins, compute_phase, symmetry):
    """Apply the same optional half-filling constraint in every model call."""
    result = model.forward(spins, compute_phase=compute_phase)
    if symmetry is not None and symmetry.U1_symm:
        n = model.system_size.prod()
        batch = spins.shape[1]
        n_down = torch.cat([spins.new_zeros(1, batch), spins.cumsum(dim=0)])
        n_seen = torch.arange(spins.shape[0] + 1).reshape(-1, 1)
        n_up = n_seen - n_down
        # The final prediction after all n spins is unused by compute_psi.
        active = n_seen < n
        forbidden = torch.stack(
            [active & (n_up >= n / 2), active & (n_down >= n / 2)],
            dim=-1,
        )
        log_prob = result[0].masked_fill(forbidden, float('-inf'))
        result[0] = log_prob - torch.logsumexp(log_prob, dim=-1, keepdim=True)
    return result


@torch.no_grad()
def sample(model, batch=10000, max_unique=1000, symmetry=None):
    """TQS weighted branching sampler; returns [n, unique] spins and weights."""
    batch0 = batch
    assert model.phys_dim == 2, "Only spin 1/2 systems are supported"
    n = model.system_size.prod()
    samples = torch.zeros(0, 1)
    sample_count = torch.tensor([batch], dtype=torch.int64)

    for _ in range(n):
        log_amp, = _conditionals(model, samples, False, symmetry)
        amp = log_amp[-1].exp()
        if len(sample_count) < max_unique:
            distribution = Binomial(total_count=sample_count, probs=amp[:, 0])
            zero_count = distribution.sample()
            one_count = sample_count - zero_count
            sample_count = torch.cat([zero_count, one_count])
            mask = sample_count > 0
            batch = samples.shape[1]
            samples = torch.cat(
                [torch.cat([samples, torch.zeros(1, batch)]),
                 torch.cat([samples, torch.ones(1, batch)])],
                dim=1,
            )
            samples = samples.T[mask].T
            sample_count = sample_count[mask]
        else:
            sampled_spins = torch.multinomial(amp, 1)
            samples = torch.cat([samples, sampled_spins.T])

    if symmetry is not None:
        samples = symmetry.apply_random(samples)
    return samples, sample_count / batch0


@torch.no_grad()
def sample_without_weight(model, batch=1000, symmetry=None):
    """Independent ancestral spin samples, shaped [n, batch]."""
    assert model.phys_dim == 2, "Only spin 1/2 systems are supported"
    n = model.system_size.prod()
    samples = torch.zeros(0, batch)
    for _ in range(n):
        log_amp, = _conditionals(model, samples, False, symmetry)
        sampled_spins = torch.multinomial(log_amp[-1].exp(), 1)
        samples = torch.cat([samples, sampled_spins.T])
    if symmetry is not None:
        samples = symmetry.apply_random(samples)
    return samples


def compute_psi(model, samples, symmetry=None, check_duplicate=True):
    """Return configuration log P and doubled phase, each shaped [batch]."""
    if symmetry is not None:
        samples, symmetry_phase = symmetry(samples)
        n_symm, n, batch0 = samples.shape
        samples = samples.transpose(0, 1).reshape(n, -1)

    if check_duplicate:
        samples, inv_idx = torch.unique(samples, dim=1, return_inverse=True)
    n, batch = samples.shape
    n_idx = torch.arange(n).reshape(n, 1)
    batch_idx = torch.arange(batch).reshape(1, batch)
    spin_idx = samples.to(torch.int64)

    log_amp, log_phase = _conditionals(model, samples, True, symmetry)
    log_amp = log_amp[:-1][n_idx, batch_idx, spin_idx].sum(dim=0)
    log_phase = log_phase[:-1][n_idx, batch_idx, spin_idx].sum(dim=0)

    if check_duplicate:
        log_amp = log_amp[inv_idx]
        log_phase = log_phase[inv_idx]
    if symmetry is not None:
        log_amp = log_amp.reshape(n_symm, batch0)
        log_phase = log_phase.reshape(n_symm, batch0)
        # TQS uses the mean probability for the magnitude and the phase of
        # the mean complex amplitude. These are not a coherent projection's
        # squared magnitude. The random-symmetry sampler matches the mixture.
        phase_mean = (
            symmetry_phase[:, None]
            * ((log_amp + 1j * log_phase) / 2).exp()
        ).mean(dim=0)
        log_phase = phase_mean.imag.atan2(phase_mean.real) * 2
        log_amp = log_amp.exp().mean(dim=0).log()
    return log_amp, log_phase


def compute_grad(model, samples, sample_weight, Eloc, symmetry=None):
    """Original TQS centered, energy-scaled VMC surrogate loss."""
    log_amp, log_phase = compute_psi(
        model, samples, symmetry, check_duplicate=False
    )
    E_model = (Eloc * sample_weight).sum().detach()
    scale = 1 / E_model.abs()
    if scale > 5:
        scale = 5
    E = Eloc - E_model
    loss = (
        (E.real * log_amp + E.imag * log_phase) * sample_weight
    ).sum() * scale
    return loss, log_amp, log_phase


def compute_observable(model, samples, sample_weight, observable,
                       batch_mean=True, symmetry=None):
    """TQS Pauli-string estimator, including connected-state amplitude ratios."""
    pauli_strs, coefs, spin_idx = observable
    n_type = len(pauli_strs)
    pauli_num = torch.tensor(
        [[ord(c) - 88 for c in pauli] for pauli in pauli_strs]
    )
    X_sites = pauli_num == 0
    Y_sites = pauli_num == 1
    Z_sites = pauli_num == 2
    flip_sites, inv_flip_idx = torch.unique(
        X_sites | Y_sites, dim=0, return_inverse=True
    )
    phase_sites, inv_phase_idx = torch.unique(
        Y_sites | Z_sites, dim=0, return_inverse=True
    )
    Y_phase = torch.tensor([1, -1j, -1, 1j])[Y_sites.sum(dim=1) % 4]

    if flip_sites.any():
        log_amp, log_phase = compute_psi(model, samples, symmetry)
    if phase_sites.any():
        spin_pm = (1 - 2 * samples).to(torch.get_default_dtype())

    flip_results = []
    for sites in flip_sites:
        if sites.any():
            flip_idx = spin_idx.T[sites].T
            flip_results.append(compute_flip(
                model, samples, flip_idx, symmetry, log_amp, log_phase
            ))
        else:
            flip_results.append(torch.ones(1))

    phase_results = []
    for sites in phase_sites:
        if sites.any():
            phase_results.append(compute_phase(spin_pm, spin_idx.T[sites].T))
        else:
            phase_results.append(torch.ones(1))

    results = []
    for i in range(n_type):
        coef = coefs[i]
        if not isinstance(coef, torch.Tensor):
            coef = torch.tensor(coef)
        if len(coef.shape) < 2:
            coef = coef.reshape(-1, 1)
        result = (coef * Y_phase[i] * phase_results[inv_phase_idx[i]]
                  * flip_results[inv_flip_idx[i]])
        if batch_mean:
            result = (sample_weight * result).sum(dim=1)
        results.append(result)
    return results


def compute_flip(model, samples, flip_idx, symmetry, log_amp, log_phase):
    """Return psi(flipped spins) / psi(spins), shaped [operators, batch]."""
    n, batch = samples.shape
    n_op, _ = flip_idx.shape
    samples_flipped = samples.expand(n_op, -1, -1).transpose(0, 1).clone()
    flip_mask = torch.zeros_like(samples_flipped, dtype=torch.bool)
    flip_mask[flip_idx, torch.arange(n_op).unsqueeze(1), :] = 1
    samples_flipped[flip_mask] = 1 - samples_flipped[flip_mask]

    log_amp_1, log_phase_1 = compute_psi(
        model, samples_flipped.reshape(n, n_op * batch), symmetry
    )
    log_amp_1 = log_amp_1.reshape(n_op, batch)
    log_phase_1 = log_phase_1.reshape(n_op, batch)
    return (((log_amp_1 - log_amp)
             + 1j * (log_phase_1 - log_phase)) / 2).exp()


def compute_phase(spin_pm, phase_idx):
    """Diagonal Pauli factors for the supplied configurations."""
    _, batch = spin_pm.shape
    spin_pm_relevant = spin_pm[
        phase_idx.unsqueeze(-1), torch.arange(batch)
    ]
    return spin_pm_relevant.prod(dim=1)
