# Vicinity TQS

A self-contained PyTorch implementation of the TQS backbone with causal
Vicinity Attention and a TQS-style VMC training wrapper. Runtime dependencies
are NumPy and PyTorch. All model and training components are implemented inside
this directory; neither official repository is imported. The model entry point
is `from VTNQS import TransformerModel`; the training entry point is
`python -m VTNQS.main`.

## Environment setup

Create the environment from this repository's root directory:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu126 -r requirements.txt
python -m pip install --no-deps -e .
```

This installs NumPy and the CUDA 12.6 build of PyTorch using the
[official PyTorch wheel index](https://pytorch.org/get-started/locally/).
The editable installation makes `VTNQS` importable from the repository root
or other working directories, without modifying the model files. The local
virtual environment, generated package metadata, and training outputs are
excluded from Git. Creating this environment does not start training.

For an existing environment, activate it with `. .venv/bin/activate`.
Exact installed dependency versions are recorded in `requirements-cu126.lock`.
To recreate those versions, substitute `requirements-cu126.lock` for
`requirements.txt` in the dependency-install command above.

The initial local environment uses Python 3.12.3, NumPy 2.5.2, and
PyTorch 2.14.0+cu126. Dependency metadata was checked with `pip check`.

## Sources

- TQS: <https://github.com/yuanhangzhang98/transformer_quantum_state>, commit
  `55e3dc34243c696da202f666160e4d9642a05bd8`, paper
  <https://arxiv.org/abs/2208.01758v4>.
- VVT: <https://github.com/OpenNLPLab/Vicinity-Vision-Transformer>, commit
  `2c49e0ffeeb6b2bab4f839df356b01f3e8431d50`, paper
  <https://arxiv.org/abs/2206.10552>.

TQS supplies the input encoding, positional encoding, post-norm transformer
backbone, amplitude head, phase head, and public model interface. VVT supplies
the ReLU query/key feature map, decomposed spatial cosine kernel, normalized
key/value aggregation, projection initialization, epsilon, and magnitude clips.
The upstream licenses are included in `LICENSE-TQS` and `LICENSE-VVT`.

## Files

- `model.py`: TQS conditioning sequence, model assembly and output heads.
- `tqs_baseline.py`: standalone copy of the official TQS model with native
  masked-softmax attention and native initialization. Its 2D outputs and initial
  state dictionary are checked against the official source.
- `pos_encoding.py`: TQS's 1D and 2D positional encodings. The 1D learned prefix
  is concatenated on each forward pass so updates and loaded weights take effect.
- `transformer_layer.py`: TQS's residual, LayerNorm, ReLU feed-forward and
  cloned-layer stack, with geometry passed to attention.
- `attention.py`: causal VVT-derived spatial linear attention.
- `model_utils.py`: weighted and unweighted autoregressive sampling,
  wavefunction scoring, connected-state ratios, Pauli observables and VMC loss.
- `Hamiltonian.py`: the VMC parts of the official Ising, XXZ, XYZ,
  Heisenberg2D and J1J2 Hamiltonians.
- `Hamiltonian_utils.py` and `symmetry.py`: local copies of TQS lattice indexing
  and symmetry operations.
- `evaluation.py`: sampled energy and magnetization.
- `optimizer.py`: Adam, the original learning-rate schedule, training loop,
  CSV/NumPy logs and model-weight checkpoints.
- `main.py`: the original TQS 1D Ising training configuration using VTNQS.
- `distributed_optimizer.py` and `distributed_main.py`: unchunked, one-process-
  per-GPU training with DDP gradient synchronization and global VMC statistics.
- `tests/validate.py`: small-system normalization, causality, sampling, exact
  Hamiltonian/gradient comparisons, checkpoint reloads and bounded VMC runs.
- `tests/validate_distributed.py`: weighted-gradient/Adam equivalence and actual
  two-GPU VMC updates, with each rank's report saved separately.

## Architecture

```text
size tokens + Hamiltonian-parameter tokens + supplied spins
    -> original TQS linear embedding and sqrt(embedding_size) scaling
    -> original TQS additive positional encoding
    -> repeated transformer blocks:
         causal spatial linear attention -> residual + LayerNorm
         Linear -> ReLU -> dropout -> Linear -> residual + LayerNorm
    -> original TQS next-spin output slice
    -> original amplitude log_softmax and doubled-phase head
```

The attention keeps the TQS embedding width and head count. There is no VVT
feature compression, image downsampling, spatial convolution, or global SE gate.
TQS's backbone dropout remains; VVT's attention aggregation has no pairwise
attention-weight dropout. As in the official TQS training example, `dropout=0`
is appropriate for deterministic autoregressive wavefunction evaluation.

## Attention adaptation

For each head, Q, K and V have shape `[T, B, d]`, where T includes the property
prefix. Q and K pass through ReLU. Spin keys receive spatial sine/cosine
features; property keys instead occupy a separate coordinate-free feature block.
All queries include a content-only block, so the property-key spatial factor is
exactly 1. No learned token classifier or extra conditioning gate is added.

For a 2D lattice, the spin/spin positional factor is exactly VVT's default sum:

```text
cos(pi * (row_query - row_key) / (2 * H))
+ cos(pi * (column_query - column_key) / (2 * W))
```

For a 1D chain, the dimensional adaptation uses one cosine factor, with the
full chain length L as its scale. This differs from interpreting the original
2D VVT formula on a 1-by-L image, which adds a constant row contribution.

The property feature block adds d channels: expanded feature width is 5d for
2D and 3d for 1D. The ideal aggregation before VVT's retained magnitude clips is:

```text
S_t = sum_{j <= t} outer(K'_j, V_j)
z_t = sum_{j <= t} K'_j
output_t = (Q'_t S_t) / (Q'_t dot z_t + 1e-4)
```

The implementation uses cumulative sums, never an explicit T-by-T mask or
attention matrix. The current input token is included, preserving TQS's
next-spin alignment. Full-prefix evaluation materializes the cumulative
key/value tensors; there is no incremental sampling cache in this model.

Geometry uses the fixed full system size, with row-major spin order. A query
uses its prediction target's site coordinate; a spin key uses its own site
coordinate. This target-coordinate convention is part of the causal adaptation.
Early property queries have no spatial query features. With all N spins
supplied, the extra final output uses the next algebraic coordinate and is
discarded when scoring, exactly as TQS discards its final prediction. No future
spin value is used to define a coordinate.

## Interface

The constructor and calls retain TQS's interface:

```python
import torch
from VTNQS import TransformerModel

model = TransformerModel(
    system_sizes=[[2, 3]],
    param_dim=1,
    embedding_size=32,
    n_head=8,
    n_hid=32,
    n_layers=8,
    dropout=0,
)
model.set_param(
    system_size=torch.tensor([2, 3]),
    param=torch.tensor([0.5]),
)

# Supply m known spins, with shape [m, batch].
spins = torch.tensor([[0], [1], [0]])
log_probabilities, doubled_phase = model(spins)
# Each output is [m + 1, batch, 2]. The last row predicts the next spin.
```

`compute_phase=False` returns `[log_probabilities]`. When all N spins are
provided, select each actual spin from the first N output rows. Sum the selected
log probabilities to get log P, and sum the selected phase outputs to get
twice the total phase; the unsymmetrized wavefunction is
`exp((log_P + 1j * doubled_phase_sum) / 2)`, following TQS's convention.

The positional encodings retain the upstream allocation conventions and
capacities (500 sites for 1D and 50-by-50 for 2D).

## Training wrapper

```text
select system size and Hamiltonian parameters
    -> sample spin configurations and their sample-count weights
    -> evaluate Hamiltonian local energies using connected configurations
    -> compute the centered TQS VMC surrogate loss
    -> backward -> Adam update -> learning-rate schedule
    -> write energy/variance logs and periodic model checkpoints
```

After installing the package into the environment above, run the default
training program explicitly:

```sh
python -m VTNQS.main
```

This starts the full configured experiment, not a smoke test. Defaults follow
the official TQS example: open-boundary Ising chains with even lengths 10--40,
field range 0.5--1.5, embedding/FFN width 32, 8 heads, 8 layers, dropout zero,
one million nominal samples and a weighted branching threshold of 100. Here
`n_iter=100000` means exactly 100000 optimizer updates; the upstream loop adds
an extra update via `n_iter += 1`. As upstream, `max_unique` is the threshold
for stopping additional branching, not a strict cap on the number of strings.

The model files are unchanged by the wrapper addition. Training uses the
original Adam settings (`betas=(0.9, 0.98)`, `eps=1e-9`) and schedule. The
optional experimental SR implementation and DMRG/exact-diagonalization solvers
are not included. TQS's Hamiltonians use Pauli matrices and retain their original
coefficient/sign conventions; they are not automatically rescaled to S=1/2
operator units.

For a 2D experiment, construct one of the local 2D Hamiltonians and use its
`param_dim` when constructing the model. For example, the following setup uses
the same wrapper with a 4-by-4 J1-J2 system:

```python
from VTNQS import TransformerModel
from VTNQS.Hamiltonian import J1J2
from VTNQS.optimizer import Optimizer

sizes = [[4, 4]]
hamiltonians = [J1J2(size, periodic=True, sign_rule=0) for size in sizes]
model = TransformerModel(
    sizes, hamiltonians[0].param_dim, 32, 8, 32, 8, dropout=0,
)
trainer = Optimizer(model, hamiltonians, output_dir='VTNQS/results/j1j2_4x4')
# Call trainer.train(...) explicitly to start training.
```

### Sampling/scoring integration

The original branching sampler and doubled-phase convention are retained.
The optional half-filling constraint is applied to the same conditional
probabilities in sampling, full-configuration scoring, and connected-state
ratios. Forbidden choices receive zero probability, and the remaining choices
are normalized. This corrects the upstream sampler-only masking and ensures the
wrapper evaluates the constrained distribution it samples. Use even site counts
for that fixed half-filling sector.

Symmetry handling retains TQS's mean-probability magnitude and phase-of-mean-
amplitude construction, with the symmetry characters included in that complex
phase average. This is distinct from using the squared magnitude of a coherent
symmetry projection. Evaluation uses the same symmetry policy as sampling.
Normalized sample weights are summed when averaging observables; unlike the
upstream `mean`, no extra division by the number of unique samples is made.
`use_symmetry=False` disables both this symmetrization and its U(1) constraint.
In particular, the upstream XXZ class enables a U(1) constraint despite having
an X field: for nonzero h, that is a restricted-sector ansatz, not a conserved
sector of that Hamiltonian. Disable it to optimize over the full spin space.

The wrapper keeps dropout at zero in the supplied training configuration.
It recomputes prefixes as in TQS; it does not add an incremental attention cache.

### Logs and checkpoints

By default, artifacts go under `VTNQS/results/`, with VTNQS-specific names:

- `config_*.json`: model, Hamiltonian and training settings.
- `training_*.csv`: one row per update with energy per site, imaginary energy,
  variance divided by site count squared, loss, learning rate and elapsed time.
- `E_*.npy`, `E_var_*.npy`: energy and variance histories, saved every 100 updates
  and at the final update.
- `model_*.ckpt`: latest model weights at the same save points.
- `ckpt_<iteration>_*.ckpt`: model weights every 10000 updates and at completion.

As in the original wrapper, checkpoints contain model weights only, not Adam,
scheduler or RNG state. `start_iter` offsets iteration labels and the schedule;
it is not an exact training-resume mechanism. Fine-tuning assumes weights have
already been loaded into a matching VTNQS model and uses the original 100000-step
schedule offset by default. Reusing an output directory and experiment name
replaces that experiment's CSV, configuration and latest-weight files.

## Two-GPU training

Activate the project environment and launch one worker per GPU:

```sh
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m VTNQS.distributed_main
```

This uses the same default Ising family, widths, layer count and Adam schedule
as `main.py`. The backbone and attention formulas are unchanged. Each process
constructs a complete model on its own GPU; DDP synchronizes the initial weights
and gradients. Rank zero chooses the system size and Hamiltonian parameters
for every update and broadcasts them. Sampling seeds differ by rank.

`--batch` is the global nominal sample count and `--max-unique` is the global
branching threshold. Both are divided across ranks, with any remainder assigned
to the first ranks. Defaults of 1000000 and 100 therefore become 500000 nominal
draws and a branching threshold of 50 per GPU. Set each global budget to at least
the number of ranks. As in the original sampler, the branching threshold is not
a strict bound on the number of strings.

**There is no sample, connected-state, gradient, or evaluation chunking in the
distributed path.** The wrapper sets `model.minibatch=None` even if a model was
constructed with a minibatch value. Each GPU evaluates its whole local workload.
Distributing independent sampling work between GPUs is the only batch partition.

For local sampling weights that sum to one, rank r contributes its nominal
sample fraction `b_r / B` to the global energy mean and variance. All ranks use
this common mean for centering and the original TQS energy scale. Since DDP
averages gradients, the local loss is multiplied by `world_size * b_r / B`.
The resulting gradient equals the weighted gradient over the combined samples,
including uneven per-rank sample counts. Sampling and local energies call the
raw model without DDP collectives; only the differentiable scoring pass goes
through DDP, once per update.

Only rank zero writes configurations, CSV/NumPy logs and model-weight checkpoints.
The default output directory is `VTNQS/results/distributed/`. Update timings
synchronize CUDA and report the maximum across ranks; file writing is outside
the timed update. Checkpoints use the original model's state dictionary without
DDP prefixes and can be loaded for single-GPU evaluation. They retain the
weights-only checkpoint policy described above.

For a fixed 4-by-4 J1-J2 example:

```sh
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m VTNQS.distributed_main --hamiltonian J1J2 --sizes 4x4 --periodic \
  --param-min 0.5 --param-max 0.5 --steps 1000 --batch 256 --max-unique 32 \
  --output-dir results/ddp_j1j2_4x4
```

The distributed entry point also accepts the local XXZ, XYZ and Heisenberg2D
Hamiltonians. Supply the corresponding chain/grid sizes and parameter ranges;
`--param-min` and `--param-max` are a pair with one entry per physical parameter.

## TKAN-condition Heisenberg experiment

The dedicated benchmark runner preserves VTNQS's current width-32, 8-head,
8-layer architecture and matches the recorded TKAN test's physical/training
protocol: a periodic 10-by-10 spin-half AF-Heisenberg lattice (J=1), 500 updates,
100 independent samples globally per update, constant learning rate 5e-4,
seed 101, no Marshall sign or symmetry restrictions, and elementwise gradient
clipping to [-10, 10] after gradient reduction. The covariance loss has no
energy-dependent rescaling. Adam uses beta1=0.9, beta2=0.999 and epsilon=1e-7;
PyTorch and Keras retain their respective epsilon/bias-correction conventions.
The current VTNQS and the previous TKAN have different architectures and
parameter counts; this is not a parameter-matched or multi-seed comparison.

```sh
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m VTNQS.benchmark_heisenberg --size 10 --steps 500 --samples 100 \
  --learning-rate 5e-4 --seed 101
```

Each GPU samples 50 configurations and evaluates all 200 bonds together. The
10,000 connected configurations per GPU are evaluated in one model call, with
`minibatch=None` and no chunking. Parallel-spin bonds are carried as unchanged
configurations and give zero transverse contribution, following the TKAN local
energy convention. The original TQS `Heisenberg2D` class is unchanged; this
runner explicitly uses positive spin-half exchange coefficients instead of
that class's sign-transformed Pauli coefficients.

The run writes `protocol.json`, `training.csv`, a checkpoint every 50 updates,
and `result.json` after all requested updates and a fresh 100-sample evaluation.
Checkpoint dictionaries contain the model, Adam state, step and protocol; RNG
state is not saved. Row k is the estimate before update k, so the post-update-500
evaluation is reported separately from the final training row.

Plot all recorded energies, plus a labeled trailing mean, with:

```sh
python -m pip install matplotlib
python -m VTNQS.plot_energy results/heisenberg_l10_s100_t500_lr5e4_seed101
```

This produces PNG, PDF, SVG and figure notes beside the unmodified CSV.

### Original TQS control

Use the same benchmark with `--model tqs` to restore the original TQS model:

```sh
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.run \
  --standalone --nproc-per-node=1 -m VTNQS.benchmark_heisenberg \
  --model tqs --size 10 --steps 500 --samples 100 --learning-rate 5e-4 \
  --seed 101 --output-dir results/tqs_heisenberg_l10_s100_t500_lr5e4_seed101
```

The Hamiltonian, sampling, covariance loss, Adam settings, gradient clipping and
output formats are shared with the VTNQS benchmark. The baseline uses native
PyTorch TransformerEncoder/TransformerEncoderLayer, including the original
packed Q/K/V projection initialization. It has the same 52,132 trainable
parameters in this configuration. This tests the complete attention replacement
and its initialization, rather than a kernel-only change with identical weights.
Different GPU counts also change the rank-specific sampling streams; timing
comparisons across server allocations are not controlled speed comparisons.

To check the standalone baseline against an official TQS checkout:

```sh
python tests/check_tqs_baseline.py --official-root /path/to/transformer_quantum_state
```

Compare recorded runs and export the full trajectory, fresh-checkpoint figure,
numeric table and descriptive analysis bundle:

```sh
python -m VTNQS.compare_heisenberg --tqs-run results/tqs_run \
  --vtnqs-run results/vtnqs_run --output-dir analysis-output/tqs_vs_vtnqs
```

The recorded seed-101 comparison is under
`analysis-output/tqs_vs_vtnqs_20260919/`. It includes both source CSVs and
protocols. There is one training run per model; the reports do not treat
individual updates as independent replicates or claim an algorithm-level
significance result.

## Validation

Run the bounded validation suite explicitly from the repository root:

```sh
python tests/validate.py --device cuda:0 --output-dir results/validation
```

To validate distributed statistics, gradients, one Adam update against a
single-process reference, identical replica weights, and six actual VMC updates:

```sh
CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --standalone --nproc-per-node=2 \
  tests/validate_distributed.py --output-dir results/distributed-validation
```

The suite records `report.json` and short training artifacts in the requested
output directory. It checks both chain and rectangular-grid inputs, prefix/full
scoring agreement, future-spin independence, probability normalization, U(1)
sampling, local energies and VMC gradients against small dense Hamiltonians,
checkpoint reloads, and seven total Adam/VMC updates.

The original TQS 1D position code cached the concatenation of learned prefix
embeddings at initialization. That prevented subsequent updates or checkpoint
loads from affecting that prefix in the forward pass. VTNQS constructs this
concatenation at each forward call; the encoding formula and backbone are
unchanged. A regression check explicitly changes the learned positions and
checks their effect on the model output.

Weighted sampler groups receive one random symmetry operation per group, so
their represented copies are correlated. Frequency checks compare independent
unweighted samples and the expanded weighted symmetry orbit with the scored
distribution; they do not treat a group's copies as independent symmetry draws.

These are functional and small-system correctness checks, not a converged
ground-state energy experiment or a speed comparison with the original TQS.
