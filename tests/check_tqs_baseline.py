"""Compare the packaged TQS baseline with the official model on 2D inputs."""

import argparse
import importlib.util
from pathlib import Path
import sys

import torch

from VTNQS.tqs_baseline import TransformerModel

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--official-root', type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.official_root.resolve()))
spec = importlib.util.spec_from_file_location('official_tqs_reference', args.official_root/'model.py')
official = importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)
torch.set_default_dtype(torch.float64)
torch.manual_seed(101)
reference = official.TransformerModel([[2, 3]], 0, 32, 8, 32, 8,
                                      dropout=0, minibatch=None)
torch.manual_seed(101)
baseline = TransformerModel([[2, 3]], 0, 32, 8, 32, 8,
                            dropout=0, minibatch=None)
assert reference.state_dict().keys() == baseline.state_dict().keys()
for name, tensor in reference.state_dict().items():
    torch.testing.assert_close(tensor, baseline.state_dict()[name], atol=0, rtol=0)
for model in (reference, baseline):
    model.set_param(torch.tensor([2, 3]), torch.empty(0))
spins = ((torch.arange(64)[:, None] >> torch.arange(5, -1, -1)) & 1).T
with torch.no_grad():
    expected = reference(spins)
    actual = baseline(spins)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    for prefix in range(6):
        outputs = baseline(spins[:prefix])
        for a, b in zip(outputs, actual):
            torch.testing.assert_close(a[-1], b[prefix], atol=1e-10, rtol=1e-10)
    logp = actual[0][:-1][torch.arange(6)[:, None], torch.arange(64), spins].sum(0)
    torch.testing.assert_close(logp.exp().sum(), torch.tensor(1.), atol=1e-10, rtol=1e-10)
print('PASS: initialization and outputs exactly match official 2D TQS; causality and normalization pass')
print('parameters:', sum(p.numel() for p in baseline.parameters()))
