"""Unchunked distributed Adam/VMC training for the existing VTNQS model.

Each rank samples and evaluates its complete local workload. Energy centering
and scaling use global weighted statistics. DDP synchronizes one gradient pass
per update; sampling and connected-state evaluation use the raw model locally.
"""

import csv
import json
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel

from .model_utils import sample, compute_psi
from .optimizer import Optimizer


@torch.no_grad()
def distributed_energy_statistics(energy, sample_weight, rank_weight, n):
    """Combine locally normalized sampling weights using each rank's mass."""
    local_mean = (energy * sample_weight).sum()
    components = torch.stack([local_mean.real, local_mean.imag]) * rank_weight
    dist.all_reduce(components, op=dist.ReduceOp.SUM)
    mean = torch.complex(components[0], components[1])
    variance = (
        ((energy - mean).abs().square() * sample_weight).sum()
        * rank_weight / n ** 2
    )
    dist.all_reduce(variance, op=dist.ReduceOp.SUM)
    return mean, variance


class DistributedVMCLoss(nn.Module):
    """One differentiable scoring pass with TQS's globally centered loss."""

    def __init__(self, model, world_size):
        super().__init__()
        self.model = model
        self.world_size = world_size

    def forward(self, samples, sample_weight, energy, mean, rank_weight,
                symmetry):
        log_amp, log_phase = compute_psi(
            self.model, samples, symmetry, check_duplicate=False
        )
        scale = 1 / mean.abs()
        if scale > 5:
            scale = 5
        centered = energy - mean
        loss = (
            (centered.real * log_amp + centered.imag * log_phase)
            * sample_weight
        ).sum() * scale
        # DDP averages gradients over ranks. This factor makes the result
        # equal to the gradient over the combined, count-weighted sample set,
        # including when the nominal sample counts differ between ranks.
        loss = loss * (self.world_size * rank_weight)
        return loss, log_amp, log_phase


class DistributedOptimizer(Optimizer):
    """TQS Adam wrapper for a torchrun-initialized NCCL process group.

    Construct the model on this rank's CUDA device before calling this class.
    batch and max_unique in train() are global budgets; minibatching is disabled.
    """

    def __init__(self, model, Hamiltonians, output_dir=None):
        model.minibatch = None
        super().__init__(model, Hamiltonians, output_dir)
        if output_dir is None:
            self.output_dir = self.output_dir / 'distributed'
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.loss_model = DistributedDataParallel(
            DistributedVMCLoss(self.model, self.world_size),
            device_ids=[torch.cuda.current_device()],
            broadcast_buffers=False,
        )

    def synchronize_condition(self):
        """Rank zero chooses the physical system used by the whole update."""
        if self.rank == 0:
            self.model.set_param()
            size_idx = self.model.size_idx
            param = self.model.param
        else:
            size_idx = torch.empty((), dtype=torch.int64)
            param = torch.empty(self.model.param_dim)
        dist.broadcast(size_idx, src=0)
        if self.model.param_dim:
            dist.broadcast(param, src=0)
        if self.rank != 0:
            self.model.set_param(self.model.system_sizes[size_idx], param)
            self.model.size_idx = size_idx
        return self.Hamiltonians[size_idx]

    def minimize_energy_step(self, H, batch, max_unique, use_symmetry=True):
        local_batch = batch // self.world_size + (self.rank < batch % self.world_size)
        local_unique = (max_unique // self.world_size
                        + (self.rank < max_unique % self.world_size))
        rank_weight = local_batch / batch
        symmetry = H.symmetry if use_symmetry else None

        # The no-grad paths deliberately do not call DDP: their numbers of
        # unique strings and connected configurations can differ by rank.
        samples, sample_weight = sample(
            self.model, local_batch, local_unique, symmetry
        )
        energy = H.Eloc(samples, sample_weight, self.model, use_symmetry)
        mean, variance = distributed_energy_statistics(
            energy, sample_weight, rank_weight, H.n
        )
        loss, log_amp, log_phase = self.loss_model(
            samples, sample_weight, energy, mean, rank_weight, symmetry
        )
        Er = (mean.real / H.n).item()
        Ei = (mean.imag / H.n).item()
        return loss, log_amp, log_phase, sample_weight, Er, Ei, variance.item()

    def train(self, n_iter, batch=10000, max_unique=1000, param_range=None,
              fine_tuning=False, ensemble_id=0, start_iter=None,
              use_symmetry=True):
        """Run complete local batches on every GPU and save on rank zero."""
        if start_iter is None:
            start_iter = 100000 if fine_tuning else 0
        if param_range is None:
            param_range = self.Hamiltonians[0].param_range
        self.model.param_range = param_range
        self.loss_model.train()
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optim,
            lambda step: self.lr_schedule(
                step, self.model.embedding_size, start_step=start_iter
            ),
        )

        name = type(self.Hamiltonians[0]).__name__
        save_str = (f'VTNQS_DDP{self.world_size}_{name}_'
                    f'{self.model.embedding_size}_{self.model.n_head}_'
                    f'{self.model.n_layers}_{ensemble_id}')
        if fine_tuning:
            sizes = 'x'.join(map(str, self.model.system_sizes[0].cpu().tolist()))
            params = '_'.join(f'{p:.2f}' for p in param_range[0].cpu().tolist())
            save_str = f'ft_{sizes}_{params}_{save_str}'

        if self.rank == 0:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            configuration = {
                'model': 'VTNQS.TransformerModel',
                'Hamiltonian': name,
                'system_sizes': self.model.system_sizes.cpu().tolist(),
                'param_range': param_range.cpu().tolist(),
                'param_dim': self.model.param_dim,
                'phys_dim': self.model.phys_dim,
                'embedding_size': self.model.embedding_size,
                'n_head': self.model.n_head,
                'n_hid': self.model.n_hid,
                'n_layers': self.model.n_layers,
                'dropout': self.model.dropout,
                'minibatch': None,
                'world_size': self.world_size,
                'batch': batch,
                'max_unique': max_unique,
                'per_rank_batch': [batch // self.world_size
                                   + (r < batch % self.world_size)
                                   for r in range(self.world_size)],
                'per_rank_max_unique': [max_unique // self.world_size
                                        + (r < max_unique % self.world_size)
                                        for r in range(self.world_size)],
                'n_iter': n_iter,
                'start_iter': start_iter,
                'fine_tuning': fine_tuning,
                'use_symmetry': use_symmetry,
                'periodic': self.Hamiltonians[0].periodic,
            }
            with (self.output_dir / f'config_{save_str}.json').open('w') as handle:
                json.dump(configuration, handle, indent=2)
            E_curve = np.zeros(n_iter)
            E_vars = np.zeros(n_iter)
            fields = ['iteration', 'system_size', 'parameters', 'energy_per_site',
                      'energy_imag_per_site', 'variance_per_site_squared',
                      'loss', 'lr', 'time_seconds', 'optimizer_seconds']
            log_file = (self.output_dir / f'training_{save_str}.csv').open(
                'w', newline=''
            )
            writer = csv.DictWriter(log_file, fieldnames=fields)
            writer.writeheader()

        for offset in range(n_iter):
            iteration = start_iter + offset + 1
            # Align update timers after any rank-zero checkpoint I/O.
            dist.barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            H = self.synchronize_condition()
            loss, _, _, _, Er, Ei, E_var = self.minimize_energy_step(
                H, batch, max_unique, use_symmetry
            )
            optim_start = time.perf_counter()
            lr = self.optim.param_groups[0]['lr']
            self.optim.zero_grad()
            loss.backward()
            self.optim.step()
            scheduler.step()

            global_loss = loss.detach().clone()
            dist.all_reduce(global_loss, op=dist.ReduceOp.SUM)
            global_loss /= self.world_size
            torch.cuda.synchronize()
            end = time.perf_counter()
            elapsed = torch.tensor([end - start, end - optim_start],
                                   dtype=torch.float64)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)

            if self.rank == 0:
                E_curve[offset] = Er
                E_vars[offset] = E_var
                step_seconds, optimizer_seconds = elapsed.cpu().tolist()
                writer.writerow({
                    'iteration': iteration,
                    'system_size': json.dumps(self.model.system_size.cpu().tolist()),
                    'parameters': json.dumps(self.model.param.cpu().tolist()),
                    'energy_per_site': Er,
                    'energy_imag_per_site': Ei,
                    'variance_per_site_squared': E_var,
                    'loss': global_loss.item(),
                    'lr': lr,
                    'time_seconds': step_seconds,
                    'optimizer_seconds': optimizer_seconds,
                })
                log_file.flush()
                print(
                    f'i = {iteration}\t GPUs = {self.world_size}\t '
                    f'E_real = {Er:.6f}\t E_imag = {Ei:.6f}\t '
                    f'E_var = {E_var:.6f}\t lr = {lr:.4e}\t '
                    f't = {step_seconds:.6f}', flush=True,
                )
                if iteration % self.save_freq == 0 or offset == n_iter - 1:
                    np.save(self.output_dir / f'E_{save_str}.npy', E_curve[:offset+1])
                    np.save(self.output_dir / f'E_var_{save_str}.npy', E_vars[:offset+1])
                    torch.save(self.model.state_dict(),
                               self.output_dir / f'model_{save_str}.ckpt')
                if iteration % self.ckpt_freq == 0 or offset == n_iter - 1:
                    torch.save(self.model.state_dict(), self.output_dir
                               / f'ckpt_{iteration}_{save_str}.ckpt')

        if self.rank == 0:
            log_file.close()
        dist.barrier()
