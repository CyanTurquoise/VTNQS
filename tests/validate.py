import argparse
import copy
import csv
import sys
import io
import json
import math
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
import torch
from VTNQS import TransformerModel
from VTNQS.Hamiltonian import Ising, J1J2
from VTNQS.model_utils import (
    _conditionals, sample, sample_without_weight, compute_psi, compute_grad
)
from VTNQS.optimizer import Optimizer

parser = argparse.ArgumentParser()
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--output-dir", default="results/validation")
args = parser.parse_args()
REPO = Path(__file__).resolve().parents[1]
ROOT = Path(args.output_dir).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
torch.set_default_device(args.device)
torch.set_default_dtype(torch.float64)
torch.manual_seed(20260919)
REPORT = {
    "commit": subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip(),
    "python": sys.version,
    "torch": torch.__version__,
    "numpy": np.__version__,
    "device": torch.cuda.get_device_name(torch.device(args.device))
              if args.device.startswith("cuda") else args.device,
    "checks": [],
}

def record(name, fn):
    start = time.perf_counter()
    try:
        detail = fn()
        entry = {"name": name, "status": "pass", "details": detail}
    except Exception:
        entry = {"name": name, "status": "fail", "error": traceback.format_exc()}
    entry["seconds"] = time.perf_counter() - start
    REPORT["checks"].append(entry)
    (ROOT / "report.json").write_text(json.dumps(REPORT, indent=2))
    print(json.dumps(entry), flush=True)

def model_for(size, layers=8):
    model = TransformerModel([size], 1, 32, 8, 32, layers, dropout=0)
    model.set_param(torch.tensor(size), torch.tensor([0.7]))
    return model

def basis(n):
    indices = torch.arange(2**n)
    shifts = torch.arange(n - 1, -1, -1)
    return ((indices[:, None] >> shifts) & 1).T

def close(actual, expected, tolerance=1e-9):
    error = float((actual - expected).abs().max().cpu())
    assert error < tolerance, f"max error {error} >= {tolerance}"
    return error

def probability_and_causality(size):
    n = math.prod(size)
    model = model_for(size)
    spins = basis(n)
    with torch.no_grad():
        full_amp, full_phase = model(spins)
        assert tuple(full_amp.shape) == (n+1, 2**n, 2)
        assert torch.isfinite(full_amp).all()
        assert torch.isfinite(full_phase).all()
        close(full_amp.exp().sum(-1), torch.ones_like(full_amp[..., 0]))
        logp, _ = compute_psi(model, spins)
        norm = float(logp.exp().sum().cpu())
        assert abs(norm - 1) < 1e-9, norm
        prefix_errors = []
        for i in range(n):
            amp, phase = model(spins[:i])
            prefix_errors += [close(amp[-1], full_amp[i]),
                              close(phase[-1], full_phase[i])]
        changed = spins.clone()
        changed[3:] = 1 - changed[3:]
        changed_amp, changed_phase = model(changed)
        future_error = max(close(changed_amp[:4], full_amp[:4]),
                           close(changed_phase[:4], full_phase[:4]))
        model.minibatch = 7
        chunk_amp, chunk_phase = model(spins)
        batch_error = max(close(chunk_amp, full_amp),
                          close(chunk_phase, full_phase))
    return {"shape": list(full_amp.shape), "normalization": norm,
            "max_prefix_error": max(prefix_errors),
            "max_future_error": future_error,
            "max_minibatch_error": batch_error,
            "parameters": sum(p.numel() for p in model.parameters())}

def samplers_and_sector():
    size = [2, 3]
    model = model_for(size)
    H = J1J2(torch.tensor(size), periodic=False)
    states = basis(6)
    with torch.no_grad():
        logp, _ = compute_psi(model, states, H.symmetry)
        norm = float(logp.exp().sum().cpu())
        assert abs(norm - 1) < 1e-9, norm
        invalid = states.sum(0) != 3
        assert torch.isneginf(logp[invalid]).all()
        samples, weights = sample(model, 4096, 128, H.symmetry)
        assert (samples.sum(0) == 3).all()
        assert abs(float(weights.sum().cpu()) - 1) < 1e-9
        sampled_logp, _ = compute_psi(model, samples, H.symmetry)
        assert torch.isfinite(sampled_logp).all()
        unweighted = sample_without_weight(model, 4096, H.symmetry)
        assert (unweighted.sum(0) == 3).all()
        prefix_model, _ = _conditionals(model, samples, True, H.symmetry)
        for i in range(6):
            row, = _conditionals(model, samples[:i], False, H.symmetry)
            assert torch.equal(torch.isneginf(row[-1]),
                               torch.isneginf(prefix_model[i]))
            finite = torch.isfinite(row[-1])
            close(row[-1][finite], prefix_model[i][finite])
        # A random symmetry is applied once per weighted group, not once per
        # represented draw. Compare independent samples and the complete
        # weighted symmetry orbit instead of assuming group copies are iid.
        ids = (unweighted.T * 2**torch.arange(5, -1, -1)).sum(1).long()
        hist = torch.bincount(ids, minlength=64) / unweighted.shape[1]
        frequency_error = float((hist - logp.exp()).abs().max().cpu())
        assert frequency_error < 0.04, frequency_error

        base_symmetry = copy.deepcopy(H.symmetry)
        base_symmetry.spin_inv_symm = False
        base_samples, base_weights = sample(model, 4096, 128, base_symmetry)
        base_logp, _ = compute_psi(model, states, base_symmetry)
        base_hist = torch.zeros(64)
        ids = (base_samples.T * 2**torch.arange(5, -1, -1)).sum(1).long()
        base_hist.index_add_(0, ids, base_weights)
        base_error = float((base_hist-base_logp.exp()).abs().max().cpu())
        assert base_error < 0.04, base_error

        orbit, orbit_weights = H.symmetry.apply_with_weight(
            base_samples, base_weights
        )
        orbit_hist = torch.zeros(64)
        ids = (orbit.T * 2**torch.arange(5, -1, -1)).sum(1).long()
        orbit_hist.index_add_(0, ids, orbit_weights)
        orbit_error = float((orbit_hist-logp.exp()).abs().max().cpu())
        assert orbit_error < 0.04, orbit_error
    return {"sector_normalization": norm, "weighted_strings": samples.shape[1],
            "unweighted_samples": unweighted.shape[1],
            "max_unweighted_frequency_error": frequency_error,
            "max_weighted_base_frequency_error": base_error,
            "max_weighted_orbit_frequency_error": orbit_error}

def dense_hamiltonian(H):
    n = int(H.n)
    pauli = {
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.diag([1, -1]).astype(np.complex128),
    }
    matrix = np.zeros((2**n, 2**n), dtype=np.complex128)
    for strings, coefficients, bonds in H.H:
        for string, coefficients_i in zip(strings, coefficients):
            values = torch.as_tensor(coefficients_i).detach().cpu().numpy().reshape(-1)
            for edge_id, sites in enumerate(bonds.detach().cpu().tolist()):
                operations = dict(zip(sites, string))
                term = np.ones((1, 1), dtype=np.complex128)
                for site in range(n):
                    term = np.kron(term, pauli[operations[site]]
                                   if site in operations else np.eye(2))
                matrix += values[0 if len(values) == 1 else edge_id] * term
    return matrix

def local_energy_check(size, symmetric):
    model = model_for(size)
    H = (Ising(torch.tensor(size), periodic=False) if len(size) == 1
         else J1J2(torch.tensor(size), periodic=False))
    symmetry = H.symmetry if symmetric else None
    all_spins = basis(math.prod(size))
    with torch.no_grad():
        logp, phase = compute_psi(model, all_spins, symmetry)
        psi = ((logp + 1j * phase) / 2).exp()
        allowed = torch.isfinite(logp)
        spins = all_spins[:, allowed]
        weights = logp[allowed].exp()
        energies = H.Eloc(spins, weights, model, use_symmetry=symmetric)
        dense = dense_hamiltonian(H)
        psi_cpu = psi.cpu().numpy()
        mask_cpu = allowed.cpu().numpy()
        expected = (dense @ psi_cpu)[mask_cpu] / psi_cpu[mask_cpu]
        error = float(np.max(np.abs(energies.cpu().numpy() - expected)))
        assert error < 1e-8, error
        energy_exact = np.vdot(psi_cpu, dense @ psi_cpu).real
        energy_weighted = float((weights * energies).sum().real.cpu())
        assert abs(energy_weighted - energy_exact) < 1e-8
    return {"max_local_energy_error": error, "exact_energy": energy_exact,
            "weighted_energy": energy_weighted, "configurations": spins.shape[1]}

def checkpoint_check(size):
    model = model_for(size)
    spins = basis(math.prod(size))[:, :8]
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(3):
        amp, phase = model(spins)
        loss = amp[:-1, :, 0].mean() + 0.01 * phase[:-1].mean()
        optim.zero_grad()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters()
                   if p.grad is not None)
        optim.step()
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = model_for(size)
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    with torch.no_grad():
        original = model(spins)
        reloaded = restored(spins)
        error = max(close(a, b, 1e-9) for a, b in zip(original, reloaded))
    return {"reload_error": error, "optimizer_updates": 3}

def learned_position_check():
    model = model_for([6])
    spins = basis(6)[:, :8]
    with torch.no_grad():
        before = model(spins)[0]
        model.pos_encoder.param_embedding.add_(
            0.1 * torch.randn_like(model.pos_encoder.param_embedding)
        )
        after = model(spins)[0]
        change = float((after-before).abs().max().cpu())
        assert change > 1e-7, f"changing learned positions changed output by {change}"
    return {"max_output_change": change}


def exact_gradient_check(size, symmetric):
    model = model_for(size, layers=2)
    H = (Ising(torch.tensor(size), periodic=False) if len(size) == 1
         else J1J2(torch.tensor(size), periodic=False))
    symmetry = H.symmetry if symmetric else None
    all_spins = basis(math.prod(size))
    with torch.no_grad():
        lp, _ = compute_psi(model, all_spins, symmetry)
        allowed = torch.isfinite(lp)
    spins = all_spins[:, allowed]
    logp, phase = compute_psi(model, spins, symmetry)
    psi = ((logp + 1j * phase) / 2).exp()
    H.update_param(model.param)
    dense = torch.tensor(dense_hamiltonian(H), dtype=torch.complex128)
    dense = dense[allowed][:, allowed]
    exact_energy = (psi.conj() @ dense @ psi).real
    parameters = list(model.parameters())
    exact_grad = torch.autograd.grad(exact_energy, parameters)
    weights = logp.detach().exp()
    eloc = H.Eloc(spins, weights, model, use_symmetry=symmetric)
    loss, _, _ = compute_grad(model, spins, weights, eloc, symmetry)
    vmc_grad = torch.autograd.grad(loss, parameters)
    scale = min(5.0, 1.0 / abs(float(exact_energy.detach().cpu())))
    max_error = max(float((g-scale*r).abs().max().cpu())
                    for g, r in zip(vmc_grad, exact_grad))
    assert max_error < 1e-8, max_error
    return {"max_gradient_error": max_error,
            "exact_energy": float(exact_energy.detach().cpu())}

def train_wrapper(size, updates):
    torch.set_default_dtype(torch.float32)
    H = (Ising(torch.tensor(size), periodic=False) if len(size) == 1
         else J1J2(torch.tensor(size), periodic=False))
    model = TransformerModel([size], H.param_dim, 32, 8, 32, 8,
                             dropout=0, minibatch=128)
    output = ROOT / ("train_" + "x".join(map(str, size)))
    trainer = Optimizer(model, [H], output_dir=output)
    trainer.train(updates, batch=128, max_unique=16,
                  param_range=torch.tensor([[0.7], [0.7]]), use_symmetry=True)
    rows = list(csv.DictReader(next(output.glob("training_*.csv")).open()))
    assert len(rows) == updates
    for row in rows:
        assert all(math.isfinite(float(row[key])) for key in
                   ["energy_per_site", "variance_per_site_squared", "loss"])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert len(list(output.glob("model_*.ckpt"))) == 1
    assert len(list(output.glob("ckpt_*.ckpt"))) == 1
    torch.set_default_dtype(torch.float64)
    return {"updates": updates, "output": str(output),
            "last_energy_per_site": float(rows[-1]["energy_per_site"]),
            "last_variance": float(rows[-1]["variance_per_site_squared"])}

record("1D probability, causality and minibatching",
       lambda: probability_and_causality([6]))
record("2D 2x3 probability, causality and minibatching",
       lambda: probability_and_causality([2, 3]))
record("2D 3x2 probability, causality and minibatching",
       lambda: probability_and_causality([3, 2]))
record("U1 sampling/scoring consistency", samplers_and_sector)
record("1D dense local energy, no symmetry",
       lambda: local_energy_check([6], False))
record("1D dense local energy, symmetry",
       lambda: local_energy_check([6], True))
record("2D dense local energy, no symmetry",
       lambda: local_energy_check([2, 3], False))
record("2D dense local energy, U1 and spin inversion",
       lambda: local_energy_check([2, 3], True))
record("1D train and checkpoint reload", lambda: checkpoint_check([6]))
record("2D train and checkpoint reload", lambda: checkpoint_check([2, 3]))
record("1D learned positional embeddings", learned_position_check)
record("1D exact VMC gradient", lambda: exact_gradient_check([4], False))
record("2D exact VMC gradient with U1 and spin inversion",
       lambda: exact_gradient_check([2, 2], True))
record("1D Adam/VMC wrapper", lambda: train_wrapper([6], 3))
record("2D Adam/VMC wrapper", lambda: train_wrapper([2, 3], 3))
record("4x4 Adam/VMC wrapper", lambda: train_wrapper([4, 4], 1))
REPORT["passed"] = sum(x["status"] == "pass" for x in REPORT["checks"])
REPORT["failed"] = len(REPORT["checks"]) - REPORT["passed"]
(ROOT / "report.json").write_text(json.dumps(REPORT, indent=2))
print(json.dumps({"passed": REPORT["passed"], "failed": REPORT["failed"],
                  "report": str(ROOT / "report.json")}), flush=True)
raise SystemExit(bool(REPORT["failed"]))
