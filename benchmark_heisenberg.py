"""Unchunked TQS/VTNQS runs under the previous TKAN Heisenberg protocol.

Uses H = sum_<ij> S_i dot S_j, S = sigma/2, with periodic boundaries.
No Marshall transformation, magnetization restriction or symmetry averaging.
The VTNQS architecture is unchanged. This runner uses the TKAN covariance loss,
constant-rate Adam and elementwise gradient clipping after DDP reduction.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel

from .distributed_optimizer import distributed_energy_statistics
from .model import TransformerModel
from .tqs_baseline import TransformerModel as OriginalTQS
from .model_utils import compute_psi, sample_without_weight


class SquareHeisenberg:
    """All samples and all periodic nearest-neighbor bonds in one evaluation."""

    def __init__(self, lattice_size):
        self.size = lattice_size
        self.n = lattice_size ** 2
        bonds = []
        for row in range(lattice_size):
            for column in range(lattice_size):
                site = row * lattice_size + column
                bonds.append((site, ((row + 1) % lattice_size) * lattice_size + column))
                bonds.append((site, row * lattice_size + (column + 1) % lattice_size))
        self.bonds = torch.tensor(bonds, dtype=torch.int64)
        self.num_bonds = len(bonds)
        self.flip_masks = torch.zeros(self.n, self.num_bonds, 1, dtype=torch.bool)
        self.flip_masks[self.bonds[:, 0], torch.arange(self.num_bonds), 0] = True
        self.flip_masks[self.bonds[:, 1], torch.arange(self.num_bonds), 0] = True

    @torch.no_grad()
    def __call__(self, model, samples):
        # samples: [N, batch]; spin +/-1 convention does not change the bond product.
        logp, phase = compute_psi(model, samples, check_duplicate=False)
        logpsi = (logp + 1j * phase) / 2
        spins = 1 - 2 * samples
        left = spins[self.bonds[:, 0]]
        right = spins[self.bonds[:, 1]]
        diagonal = 0.25 * (left * right).sum(dim=0)
        opposite = left != right
        tiled = samples[:, None, :].expand(self.n, self.num_bonds, samples.shape[1])
        flipped = torch.where(
            self.flip_masks & opposite[None, :, :], 1 - tiled, tiled
        )
        connected_logp, connected_phase = compute_psi(
            model, flipped.reshape(self.n, -1), check_duplicate=False
        )
        connected_logpsi = ((connected_logp + 1j * connected_phase) / 2).reshape(
            self.num_bonds, samples.shape[1]
        )
        ratios = (connected_logpsi - logpsi[None, :]).exp()
        return diagonal + 0.5 * (opposite * ratios).sum(dim=0)


class CovarianceLoss(nn.Module):
    """2 Re <conj(log psi) (E_local - global_mean)> without energy rescaling."""

    def __init__(self, model, world_size):
        super().__init__()
        self.model = model
        self.world_size = world_size

    def forward(self, samples, energy, mean, rank_weight):
        logp, phase = compute_psi(self.model, samples, check_duplicate=False)
        centered = energy - mean
        loss = (centered.real * logp + centered.imag * phase).mean()
        return loss * (self.world_size * rank_weight), logp.detach().mean()


@torch.no_grad()
def real_variance(energy, mean, rank_weight, n):
    value = ((energy.real - mean.real) / n).square().mean() * rank_weight
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['vtnqs', 'tqs'], default='vtnqs')
    parser.add_argument('--size', type=int, default=10)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--learning-rate', type=float, default=5e-4)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--output-dir', default='results/heisenberg_l10_s100_t500_lr5e4_seed101')
    args = parser.parse_args()
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    torch.set_default_device(device)
    torch.set_default_dtype(torch.float32)
    dist.init_process_group('nccl', device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(args.seed)
    model_class = OriginalTQS if args.model == 'tqs' else TransformerModel
    model = model_class([[args.size, args.size]], 0, 32, 8, 32, 8,
                        dropout=0, minibatch=None)
    model.set_param(torch.tensor([args.size, args.size]), torch.empty(0))
    loss_model = DistributedDataParallel(CovarianceLoss(model, world),
                                        device_ids=[local_rank], broadcast_buffers=False)
    hamiltonian = SquareHeisenberg(args.size)
    # Named hyperparameters match Keras Adam in the recorded TKAN run.
    # PyTorch and Keras retain their own epsilon/bias-correction implementations.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate,
                                 betas=(0.9, 0.999), eps=1e-7)
    torch.manual_seed(args.seed + rank)
    local_samples = args.samples // world + (rank < args.samples % world)
    rank_weight = local_samples / args.samples
    weights = torch.full((local_samples,), 1 / local_samples)
    output = Path(args.output_dir).resolve()
    protocol = {
        'model': 'TQS' if args.model == 'tqs' else 'VTNQS',
        'attention': 'native masked softmax' if args.model == 'tqs' else 'causal vicinity linear',
        'attention_initialization': 'native PyTorch TQS' if args.model == 'tqs' else 'VVT truncated normal',
        'tqs_reference_commit': '55e3dc34243c696da202f666160e4d9642a05bd8',
        'lattice_size': args.size, 'num_spins': hamiltonian.n,
        'num_bonds': hamiltonian.num_bonds, 'boundary_condition': 'periodic',
        'hamiltonian': 'sum_nearest_neighbors S_i dot S_j; S=sigma/2; J=1',
        'j1': 1.0, 'j2': 0.0, 'steps': args.steps,
        'samples_per_step': args.samples, 'sampling': 'independent ancestral samples',
        'world_size': world,
        'samples_per_rank': [args.samples // world + (r < args.samples % world)
                             for r in range(world)],
        'learning_rate': args.learning_rate, 'learning_rate_schedule': 'constant',
        'optimizer': 'torch.optim.Adam', 'betas': [0.9, 0.999], 'epsilon': 1e-7,
        'gradient_clip': [-10, 10], 'gradient_clip_after_DDP_reduction': True,
        'energy_loss_rescaling': False, 'seed': args.seed,
        'rank_sampling_seeds': [args.seed+r for r in range(world)],
        'embedding_size': 32, 'n_head': 8, 'n_hid': 32, 'n_layers': 8,
        'parameter_count': sum(p.numel() for p in model.parameters()),
        'dtype': 'float32', 'dropout': 0, 'minibatch': None, 'chunking': False,
        'connected_configurations_per_step': args.samples * hamiltonian.num_bonds,
        'apply_marshall_sign': False, 'U1': False, 'C4v': False, 'spin_parity': False,
        'global_spin_flip': False,
        'energy_row_semantics': 'row k is sampled before update k, after k-1 updates',
        'primary_metric': 'last_10_mean_training_energy_per_site',
        'torch': str(torch.__version__), 'GPU': torch.cuda.get_device_name(device),
        'cpu_threads': torch.get_num_threads(),
        'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'commit': subprocess.check_output(
            ['git', '-C', str(Path(__file__).resolve().parent), 'rev-parse', 'HEAD'],
            text=True,
        ).strip(),
    }
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / 'protocol.json').write_text(json.dumps(protocol, indent=2))
        log_file = (output / 'training.csv').open('w', newline='')
        columns = ['step', 'energy_per_site', 'energy_std_per_site',
                   'energy_imaginary_per_site', 'loss', 'mean_log_probability',
                   'learning_rate', 'step_seconds']
        writer = csv.DictWriter(log_file, fieldnames=columns)
        writer.writeheader()
        rows = []
        print('RUN_START ' + json.dumps(protocol), flush=True)
    dist.barrier()
    wall_start = time.perf_counter()

    for step in range(1, args.steps + 1):
        dist.barrier()
        torch.cuda.synchronize()
        started = time.perf_counter()
        samples = sample_without_weight(model, local_samples)
        energy = hamiltonian(model, samples)
        mean, _ = distributed_energy_statistics(energy, weights, rank_weight, hamiltonian.n)
        var_real = real_variance(energy, mean, rank_weight, hamiltonian.n)
        optimizer.zero_grad()
        loss, mean_logp = loss_model(samples, energy, mean, rank_weight)
        loss.backward()
        torch.nn.utils.clip_grad_value_(model.parameters(), 10.0)
        optimizer.step()
        statistics = torch.stack([loss.detach() / world, mean_logp * rank_weight])
        dist.all_reduce(statistics, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        elapsed = torch.tensor(time.perf_counter() - started, dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        if rank == 0:
            row = {
                'step': step, 'energy_per_site': (mean.real / hamiltonian.n).item(),
                'energy_std_per_site': var_real.sqrt().item(),
                'energy_imaginary_per_site': (mean.imag / hamiltonian.n).item(),
                'loss': statistics[0].item(), 'mean_log_probability': statistics[1].item(),
                'learning_rate': optimizer.param_groups[0]['lr'],
                'step_seconds': elapsed.item(),
            }
            rows.append(row)
            writer.writerow(row)
            log_file.flush()
            if step == 1 or step % 10 == 0:
                print(f"step={step} E/site={row['energy_per_site']:.8f} "
                      f"Im(E)/site={row['energy_imaginary_per_site']:.3e} "
                      f"seconds={row['step_seconds']:.3f}", flush=True)
            if step % 50 == 0 or step == args.steps:
                torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                            'step': step, 'protocol': protocol},
                           output / f'checkpoint_{step:05d}.pt')

    dist.barrier()
    training_wall_seconds = time.perf_counter() - wall_start
    # Independent post-update evaluation, with the same unchunked sample budget.
    final_samples = sample_without_weight(model, local_samples)
    final_energy = hamiltonian(model, final_samples)
    final_mean, _ = distributed_energy_statistics(final_energy, weights, rank_weight,
                                                 hamiltonian.n)
    final_var = real_variance(final_energy, final_mean, rank_weight, hamiltonian.n)
    if rank == 0:
        log_file.close()
        energies = np.array([row['energy_per_site'] for row in rows])
        times = np.array([row['step_seconds'] for row in rows])
        result = {
            'status': 'complete', 'completed_steps': args.steps,
            'first_training_energy_per_site': float(energies[0]),
            'last_training_energy_per_site': float(energies[-1]),
            'last_10_mean_training_energy_per_site': float(energies[-10:].mean()),
            'last_20_mean_training_energy_per_site': float(energies[-20:].mean()),
            'minimum_training_energy_per_site': float(energies.min()),
            'fresh_evaluation_samples': args.samples,
            'fresh_energy_per_site': (final_mean.real / hamiltonian.n).item(),
            'fresh_energy_sem_per_site': math.sqrt(final_var.item() / (args.samples-1)),
            'fresh_imaginary_energy_per_site': (final_mean.imag / hamiltonian.n).item(),
            'training_seconds': float(times.sum()),
            'training_wall_seconds': training_wall_seconds,
            'first_step_seconds': float(times[0]),
            'median_step_seconds': float(np.median(times)),
            'mean_step_seconds_after_first': float(times[1:].mean()),
            'checkpoint': f'checkpoint_{args.steps:05d}.pt',
            'protocol': protocol,
        }
        (output / 'result.json').write_text(json.dumps(result, indent=2))
        print('RUN_DONE ' + json.dumps(result), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
