"""Two-GPU correctness checks for the unchunked VMC wrapper.

Run: torchrun --standalone --nproc-per-node=2 tests/validate_distributed.py
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import time

import torch
import torch.distributed as dist
from torch.nn.utils import parameters_to_vector

from VTNQS import TransformerModel
from VTNQS.Hamiltonian import Ising, J1J2
from VTNQS.distributed_optimizer import (
    DistributedOptimizer, distributed_energy_statistics,
)
from VTNQS.model_utils import compute_grad


def basis(n):
    integers = torch.arange(2 ** n)
    shifts = torch.arange(n - 1, -1, -1)
    return ((integers[:, None] >> shifts) & 1).T


def make_model(size, layers=2, minibatch=None):
    model = TransformerModel([size], 1, 32, 8, 32, layers,
                             dropout=0, minibatch=minibatch)
    model.set_param(torch.tensor(size), torch.tensor([0.7]))
    return model


def replica_error(model):
    vector = parameters_to_vector(model.parameters()).detach()
    rank_zero = vector.clone()
    dist.broadcast(rank_zero, src=0)
    error = (vector - rank_zero).abs().max()
    dist.all_reduce(error, op=dist.ReduceOp.MAX)
    return error.item()


def equivalence(size, output):
    torch.set_default_dtype(torch.float64)
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.manual_seed(1234 + rank)
    H = (Ising(torch.tensor(size), periodic=False) if len(size) == 1
         else J1J2(torch.tensor(size), periodic=False))
    symmetry = H.symmetry
    # Deliberately supply minibatch=1: the distributed wrapper must disable it.
    model = make_model(size, minibatch=1)
    trainer = DistributedOptimizer(model, [H], output)
    assert model.minibatch is None
    assert replica_error(model) == 0

    spins = basis(math.prod(size))
    if symmetry.U1_symm:
        spins = spins[:, spins.sum(0) == math.prod(size) / 2]
    counts = torch.arange(1, spins.shape[1] + 1, dtype=torch.float64)
    weights = counts / counts.sum()
    energy = H.Eloc(spins, weights, model, use_symmetry=True)
    local_idx = torch.arange(rank, spins.shape[1], world)
    rank_weight = weights[local_idx].sum().item()
    local_weights = weights[local_idx] / rank_weight
    mean, variance = distributed_energy_statistics(
        energy[local_idx], local_weights, rank_weight, H.n
    )
    expected_mean = (energy * weights).sum()
    expected_variance = ((energy-expected_mean).abs().square() * weights).sum() / H.n**2
    torch.testing.assert_close(mean, expected_mean, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(variance, expected_variance, atol=1e-10, rtol=1e-10)

    trainer.optim.zero_grad()
    loss, _, _ = trainer.loss_model(
        spins[:, local_idx], local_weights, energy[local_idx],
        mean, rank_weight, symmetry,
    )
    loss.backward()

    reference = make_model(size)
    reference.load_state_dict(model.state_dict())
    reference_loss, _, _ = compute_grad(reference, spins, weights, energy, symmetry)
    reference_loss.backward()
    gradient_error = max(
        (actual.grad - expected.grad).abs().max().item()
        for actual, expected in zip(model.parameters(), reference.parameters())
    )
    assert gradient_error < 1e-9, gradient_error

    trainer.optim.param_groups[0]['lr'] = 1e-3
    reference_optimizer = torch.optim.Adam(
        reference.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-9
    )
    trainer.optim.step()
    reference_optimizer.step()
    update_error = max(
        (actual - expected).abs().max().item()
        for actual, expected in zip(model.parameters(), reference.parameters())
    )
    assert update_error < 1e-8, update_error
    replicas = replica_error(model)
    assert replicas == 0, replicas
    return {'rank_weight': rank_weight, 'mean_error': (mean-expected_mean).abs().item(),
            'variance_error': (variance-expected_variance).abs().item(),
            'gradient_error': gradient_error, 'Adam_update_error': update_error,
            'replica_parameter_error': replicas, 'minibatch': model.minibatch}


def training(size, output):
    torch.set_default_dtype(torch.float32)
    rank = dist.get_rank()
    torch.manual_seed(5678)
    H = (Ising(torch.tensor(size), periodic=False) if len(size) == 1
         else J1J2(torch.tensor(size), periodic=False))
    model = make_model(size, layers=8, minibatch=1)
    trainer = DistributedOptimizer(model, [H], output)
    torch.manual_seed(5678 + rank)
    trainer.train(3, batch=255, max_unique=31,
                  param_range=torch.tensor([[0.7], [0.7]]), use_symmetry=True)
    assert model.minibatch is None
    assert all(torch.isfinite(p).all() for p in model.parameters())
    replicas = replica_error(model)
    assert replicas == 0, replicas
    assert model.system_size.cpu().tolist() == size
    torch.testing.assert_close(model.param, torch.tensor([0.7]))

    details = {'updates': 3, 'replica_parameter_error': replicas,
               'minibatch': None, 'output': str(output)}
    if rank == 0:
        rows = list(csv.DictReader(next(output.glob('training_*.csv')).open()))
        assert len(rows) == 3
        for row in rows:
            assert all(math.isfinite(float(row[field])) for field in
                       ['energy_per_site', 'variance_per_site_squared', 'loss'])
        configuration = json.loads(next(output.glob('config_*.json')).read_text())
        assert configuration['world_size'] == 2
        assert configuration['per_rank_batch'] == [128, 127]
        assert configuration['per_rank_max_unique'] == [16, 15]
        assert configuration['minibatch'] is None
        checkpoints = list(output.glob('model_*.ckpt'))
        assert len(checkpoints) == 1
        assert len(list(output.glob('ckpt_*.ckpt'))) == 1
        saved = torch.load(checkpoints[0], weights_only=True)
        for name, parameter in model.state_dict().items():
            torch.testing.assert_close(saved[name], parameter, atol=0, rtol=0)
        details['step_seconds'] = [float(row['time_seconds']) for row in rows]
        details['energies_per_site'] = [float(row['energy_per_site']) for row in rows]
    dist.barrier()
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', default='results/distributed-validation')
    args = parser.parse_args()
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    torch.set_default_device(device)
    dist.init_process_group(backend='nccl', device_id=device)
    rank = dist.get_rank()
    output = Path(args.output_dir).resolve()
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    report = {
        'rank': rank,
        'world_size': dist.get_world_size(),
        'device': str(device),
        'GPU': torch.cuda.get_device_name(device),
        'torch': torch.__version__,
        'commit': subprocess.check_output(
            ['git', '-C', str(Path(__file__).resolve().parents[1]), 'rev-parse', 'HEAD'],
            text=True,
        ).strip(),
        'checks': [],
    }
    cases = [('1D weighted-gradient and Adam equivalence', equivalence, [4]),
             ('2D U1 weighted-gradient and Adam equivalence', equivalence, [2, 2]),
             ('1D distributed VMC training', training, [6]),
             ('4x4 distributed VMC training', training, [4, 4])]
    for index, (name, function, size) in enumerate(cases):
        start = time.perf_counter()
        details = function(size, output / f'case_{index}')
        entry = {'name': name, 'status': 'pass', 'details': details,
                 'seconds': time.perf_counter()-start}
        report['checks'].append(entry)
        (output / f'rank_{rank}.json').write_text(json.dumps(report, indent=2))
        print(json.dumps({'rank': rank, **entry}), flush=True)
    report['passed'] = len(cases)
    report['failed'] = 0
    (output / f'rank_{rank}.json').write_text(json.dumps(report, indent=2))
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
