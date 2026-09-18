"""Independent Adam/VMC training wrapper adapted from official TQS.

Source: yuanhangzhang98/transformer_quantum_state/optimizer.py; LICENSE-TQS.
Keeps the original Adam parameters, learning-rate schedule and VMC loss.
Adds package-local output paths, CSV logs and final model-weight saving.
The experimental per-layer SR branch is not part of this Adam wrapper.
"""

import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from .model_utils import sample, compute_grad


class Optimizer:
    def __init__(self, model, Hamiltonians, output_dir=None):
        self.model = model
        self.Hamiltonians = Hamiltonians
        self.model.param_range = Hamiltonians[0].param_range
        self.optim = torch.optim.Adam(
            self.model.parameters(), lr=1, betas=(0.9, 0.98), eps=1e-9
        )
        self.save_freq = 100
        self.ckpt_freq = 10000
        self.output_dir = (Path(__file__).resolve().parent / 'results'
                           if output_dir is None else Path(output_dir))

    @staticmethod
    def lr_schedule(step, model_size, factor=5.0, warmup=4000, start_step=0):
        step = step + start_step
        if step < 1:
            step = 1
        return factor * (
            model_size ** (-0.5)
            * min(step ** (-0.75), step * warmup ** (-1.75))
        )

    def minimize_energy_step(self, H, batch, max_unique, use_symmetry=True):
        symmetry = H.symmetry if use_symmetry else None
        samples, sample_weight = sample(self.model, batch, max_unique, symmetry)
        energy = H.Eloc(samples, sample_weight, self.model, use_symmetry)
        E_mean = (energy * sample_weight).sum()
        E_var = (
            ((energy - E_mean).abs() ** 2 * sample_weight).sum() / H.n ** 2
        ).detach().cpu().item()
        Er = (E_mean.real / H.n).detach().cpu().item()
        Ei = (E_mean.imag / H.n).detach().cpu().item()
        loss, log_amp, log_phase = compute_grad(
            self.model, samples, sample_weight, energy, symmetry
        )
        return loss, log_amp, log_phase, sample_weight, Er, Ei, E_var

    def train(self, n_iter, batch=10000, max_unique=1000, param_range=None,
              fine_tuning=False, ensemble_id=0, start_iter=None,
              use_symmetry=True):
        """Perform n_iter Adam updates and write logs and model weights.

        start_iter sets the iteration labels and learning-rate offset; it
        does not restore Adam state. Load model weights before fine-tuning.
        """
        if start_iter is None:
            start_iter = 100000 if fine_tuning else 0
        if param_range is None:
            param_range = self.Hamiltonians[0].param_range
        self.model.param_range = param_range
        self.model.train()

        name = type(self.Hamiltonians[0]).__name__
        save_str = (f'VTNQS_{name}_{self.model.embedding_size}_'
                    f'{self.model.n_head}_{self.model.n_layers}_{ensemble_id}')
        if fine_tuning:
            size_label = 'x'.join(
                str(size) for size in self.model.system_sizes[0].cpu().tolist()
            )
            param_label = '_'.join(
                f'{value:.2f}' for value in param_range[0].cpu().tolist()
            )
            save_str = f'ft_{size_label}_{param_label}_{save_str}'

        self.output_dir.mkdir(parents=True, exist_ok=True)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optim,
            lambda step: self.lr_schedule(
                step, self.model.embedding_size, start_step=start_iter
            ),
        )
        E_curve = np.zeros(n_iter)
        E_vars = np.zeros(n_iter)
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
            'minibatch': self.model.minibatch,
            'n_iter': n_iter,
            'batch': batch,
            'max_unique': max_unique,
            'use_symmetry': use_symmetry,
            'fine_tuning': fine_tuning,
            'start_iter': start_iter,
            'periodic': self.Hamiltonians[0].periodic,
        }
        with (self.output_dir / f'config_{save_str}.json').open('w') as handle:
            json.dump(configuration, handle, indent=2)

        fields = ['iteration', 'system_size', 'parameters', 'energy_per_site',
                  'energy_imag_per_site', 'variance_per_site_squared',
                  'loss', 'lr', 'time_seconds', 'optimizer_seconds']
        with (self.output_dir / f'training_{save_str}.csv').open(
            'w', newline=''
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for offset in range(n_iter):
                iteration = start_iter + offset + 1
                start = time.perf_counter()
                self.model.set_param()
                H = self.Hamiltonians[self.model.size_idx]
                loss, _, _, _, Er, Ei, E_var = self.minimize_energy_step(
                    H, batch, max_unique, use_symmetry
                )

                optim_start = time.perf_counter()
                lr = self.optim.param_groups[0]['lr']
                self.optim.zero_grad()
                loss.backward()
                self.optim.step()
                scheduler.step()
                loss_value = loss.detach().cpu().item()
                end = time.perf_counter()

                E_curve[offset] = Er
                E_vars[offset] = E_var
                writer.writerow({
                    'iteration': iteration,
                    'system_size': json.dumps(self.model.system_size.cpu().tolist()),
                    'parameters': json.dumps(self.model.param.cpu().tolist()),
                    'energy_per_site': Er,
                    'energy_imag_per_site': Ei,
                    'variance_per_site_squared': E_var,
                    'loss': loss_value,
                    'lr': lr,
                    'time_seconds': end - start,
                    'optimizer_seconds': end - optim_start,
                })
                handle.flush()
                print(
                    f'i = {iteration}\t E_real = {Er:.6f}\t '
                    f'E_imag = {Ei:.6f}\t E_var = {E_var:.6f}\t '
                    f'n = {self.model.system_size.prod()}\t lr = {lr:.4e}\t '
                    f't = {end - start:.6f}',
                    flush=True,
                )

                if iteration % self.save_freq == 0 or offset == n_iter - 1:
                    np.save(self.output_dir / f'E_{save_str}.npy',
                            E_curve[:offset + 1])
                    np.save(self.output_dir / f'E_var_{save_str}.npy',
                            E_vars[:offset + 1])
                    torch.save(self.model.state_dict(),
                               self.output_dir / f'model_{save_str}.ckpt')
                if iteration % self.ckpt_freq == 0 or offset == n_iter - 1:
                    torch.save(
                        self.model.state_dict(),
                        self.output_dir / f'ckpt_{iteration}_{save_str}.ckpt',
                    )
