"""Run unchunked multi-GPU VMC with torchrun, one process per CUDA device.

Example: torchrun --standalone --nproc-per-node=2 -m VTNQS.distributed_main
"""

import argparse
import os

import torch
import torch.distributed as dist

from .Hamiltonian import Ising, XXZ, XYZ, Heisenberg2D, J1J2
from .distributed_optimizer import DistributedOptimizer
from .model import TransformerModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hamiltonian', choices=['Ising', 'XXZ', 'XYZ',
                                                 'Heisenberg2D', 'J1J2'],
                        default='Ising')
    parser.add_argument('--sizes', nargs='+', default=[str(n) for n in range(10, 41, 2)],
                        help='Chain lengths or grids, for example 16 or 4x4 6x6')
    parser.add_argument('--periodic', action='store_true')
    parser.add_argument('--sign-rule', type=int, choices=[0, 1, 2], default=0)
    parser.add_argument('--param-min', type=float, nargs='+')
    parser.add_argument('--param-max', type=float, nargs='+')
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--batch', type=int, default=1000000,
                        help='Global nominal sample count, divided across ranks')
    parser.add_argument('--max-unique', type=int, default=100,
                        help='Global branching threshold, divided across ranks')
    parser.add_argument('--embedding-size', type=int, default=32)
    parser.add_argument('--heads', type=int, default=8)
    parser.add_argument('--hidden-size', type=int, default=32)
    parser.add_argument('--layers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20260919)
    parser.add_argument('--output-dir')
    parser.add_argument('--no-symmetry', action='store_true')
    args = parser.parse_args()

    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    torch.set_default_device(device)
    torch.set_default_dtype(torch.float32)
    dist.init_process_group(backend='nccl', device_id=device)
    torch.manual_seed(args.seed)

    sizes = [[int(value) for value in size.split('x')] for size in args.sizes]
    constructors = {'Ising': Ising, 'XXZ': XXZ, 'XYZ': XYZ,
                    'Heisenberg2D': Heisenberg2D, 'J1J2': J1J2}
    constructor = constructors[args.hamiltonian]
    kwargs = {'periodic': args.periodic}
    if args.hamiltonian == 'J1J2':
        kwargs['sign_rule'] = args.sign_rule
    Hamiltonians = [constructor(size, **kwargs) for size in sizes]
    model = TransformerModel(
        sizes, Hamiltonians[0].param_dim, args.embedding_size, args.heads,
        args.hidden_size, args.layers, dropout=0, minibatch=None,
    )
    trainer = DistributedOptimizer(model, Hamiltonians, args.output_dir)
    # Model parameters have been synchronized by DDP. Sampling streams differ.
    torch.manual_seed(args.seed + dist.get_rank())
    if dist.get_rank() == 0:
        print(f'GPUs: {dist.get_world_size()}; minibatch: None; '
              f'parameters: {sum(p.numel() for p in model.parameters())}', flush=True)

    param_range = None
    if args.param_min is not None:
        param_range = torch.tensor([args.param_min, args.param_max])
    trainer.train(
        args.steps, batch=args.batch, max_unique=args.max_unique,
        param_range=param_range, ensemble_id=args.seed,
        use_symmetry=not args.no_symmetry,
    )
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
