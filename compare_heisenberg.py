"""Descriptive, single-run TQS/VTNQS comparison from recorded experiment data."""

import argparse
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read_run(directory, label):
    with (directory / 'training.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    result = json.loads((directory / 'result.json').read_text())
    protocol = json.loads((directory / 'protocol.json').read_text())
    steps = np.array([int(row['step']) for row in rows])
    energy = np.array([float(row['energy_per_site']) for row in rows])
    assert len(rows) == protocol['steps'] == result['completed_steps'] == 500
    assert np.array_equal(steps, np.arange(1, 501))
    assert np.isfinite(energy).all()
    assert {float(row['learning_rate']) for row in rows} == {0.0005}
    assert protocol['samples_per_step'] == 100 and protocol['chunking'] is False
    return {'label': label, 'directory': directory, 'rows': rows, 'result': result,
            'protocol': protocol, 'steps': steps, 'energy': energy}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tqs-run', type=Path, required=True)
    parser.add_argument('--vtnqs-run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    runs = [read_run(args.tqs_run, 'Original TQS'), read_run(args.vtnqs_run, 'VTNQS')]
    tqs, vicinity = runs
    output = args.output_dir
    figures = output / 'figures'
    source = output / 'source-data'
    figures.mkdir(parents=True, exist_ok=True)
    source.mkdir(parents=True, exist_ok=True)

    matched_fields = ['lattice_size', 'num_spins', 'num_bonds', 'boundary_condition',
                      'hamiltonian', 'j1', 'j2', 'steps', 'samples_per_step', 'sampling',
                      'learning_rate', 'learning_rate_schedule', 'optimizer', 'betas',
                      'epsilon', 'gradient_clip', 'energy_loss_rescaling', 'seed',
                      'embedding_size', 'n_head', 'n_hid', 'n_layers', 'parameter_count',
                      'dtype', 'dropout', 'minibatch', 'chunking', 'apply_marshall_sign',
                      'U1', 'C4v', 'spin_parity', 'global_spin_flip', 'torch']
    for field in matched_fields:
        assert tqs['protocol'][field] == vicinity['protocol'][field], field

    table = []
    for slug, run in zip(('tqs', 'vtnqs'), runs):
        for name in ('training.csv', 'protocol.json', 'result.json'):
            shutil.copyfile(run['directory']/name, source/f'{slug}_{name}')
        result, protocol, energy = run['result'], run['protocol'], run['energy']
        table.append({
            'model': run['label'], 'runs': 1, 'seed': protocol['seed'],
            'parameters': protocol['parameter_count'],
            'first100_mean_energy_per_site': float(energy[:100].mean()),
            'last10_mean_energy_per_site': float(energy[-10:].mean()),
            'last10_temporal_sd': float(energy[-10:].std(ddof=1)),
            'fresh_energy_per_site': result['fresh_energy_per_site'],
            'fresh_mc_sem_per_site': result['fresh_energy_sem_per_site'],
            'fresh_samples': result['fresh_evaluation_samples'],
            'training_wall_seconds': result['training_wall_seconds'],
            'mean_step_seconds_after_first': result['mean_step_seconds_after_first'],
            'GPU': protocol['GPU'], 'GPU_count': protocol['world_size'],
        })
    with (output/'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    delta_tail = table[1]['last10_mean_energy_per_site']-table[0]['last10_mean_energy_per_site']
    delta_fresh = table[1]['fresh_energy_per_site']-table[0]['fresh_energy_per_site']
    early_lower = min(table, key=lambda r: r['first100_mean_energy_per_site'])['model']
    tail_lower = min(table, key=lambda r: r['last10_mean_energy_per_site'])['model']
    fresh_lower = min(table, key=lambda r: r['fresh_energy_per_site'])['model']
    conclusion = (
        'The original TQS baseline does not improve the endpoint energy in these runs. '
        'This does not support blaming the weak 500-update performance solely on '
        'the vicinity-attention addition.' if delta_tail < 0 and delta_fresh < 0 else
        'The original TQS baseline has lower endpoint energy in these runs, which '
        'motivates a more controlled test of the complete attention replacement.'
        if delta_tail > 0 and delta_fresh > 0 else
        'The endpoint metrics disagree or tie; no consistent ordering is observed.'
    )

    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
        'font.size': 9, 'axes.labelsize': 10, 'axes.titlesize': 12,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': 0.8, 'legend.frameon': False,
        'svg.fonttype': 'none', 'pdf.fonttype': 42,
    })
    colors = ['#b96b32', '#245d82']
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    for run, color in zip(runs, colors):
        energy = run['energy']
        smooth = np.array([energy[max(0, i-19):i+1].mean() for i in range(len(energy))])
        ax.plot(run['steps'], energy, color=color, linewidth=0.65, alpha=0.28)
        ax.plot(run['steps'], smooth, color=color, linewidth=1.7, label=run['label'])
    ax.set_title('Heisenberg training: original TQS vs VTNQS', loc='left', pad=30)
    ax.text(0, 1.035, '10 × 10 periodic lattice | 100 samples/update | LR = 0.0005 | seed 101',
            transform=ax.transAxes, fontsize=8, color='#444444')
    ax.set_xlabel('VMC update')
    ax.set_ylabel(r'Energy per site, $E/N$ ($J=1$)')
    ax.set_xlim(1, 500)
    ax.grid(axis='y', color='#dce1e5', linewidth=0.5, alpha=0.7)
    ax.legend(title='Solid: trailing mean (up to 20 updates)\nLight: all recorded estimates',
              title_fontsize=8, fontsize=9, loc='upper right')
    fig.savefig(figures/'energy_comparison.png', dpi=600)
    fig.savefig(figures/'energy_comparison.pdf')
    fig.savefig(figures/'energy_comparison.svg')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.5, 3.2), constrained_layout=True)
    for index, (row, color) in enumerate(zip(table, colors)):
        ax.errorbar(index, row['fresh_energy_per_site'], yerr=row['fresh_mc_sem_per_site'],
                    fmt='o', markersize=6, capsize=4, color=color, linewidth=1.4)
    ax.set_xticks([0, 1], ['Original TQS', 'VTNQS'])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel(r'Fresh energy per site, $E/N$')
    ax.set_title('Post-update-500 evaluation', fontsize=10, pad=25)
    ax.text(0.5, 1.035, '100 fresh samples each; bars = 1 MC SEM',
            transform=ax.transAxes, ha='center', fontsize=8, color='#444444')
    ax.grid(axis='y', color='#dce1e5', linewidth=0.5, alpha=0.7)
    fig.savefig(figures/'fresh_checkpoint_comparison.png', dpi=600)
    fig.savefig(figures/'fresh_checkpoint_comparison.pdf')
    fig.savefig(figures/'fresh_checkpoint_comparison.svg')
    plt.close(fig)

    md_table = '| Model | Last-10 mean E/N | Last-10 temporal SD | Fresh E/N | MC SEM | Wall time (s) | GPU configuration |\n'
    md_table += '|---|---:|---:|---:|---:|---:|---|\n'
    for row in table:
        md_table += (f"| {row['model']} | {row['last10_mean_energy_per_site']:.8f} | "
                     f"{row['last10_temporal_sd']:.8f} | {row['fresh_energy_per_site']:.8f} | "
                     f"{row['fresh_mc_sem_per_site']:.8f} | {row['training_wall_seconds']:.3f} | "
                     f"{row['GPU_count']} × {row['GPU']} |\n")
    limitations = (
        'There is one training run per model. Training updates are serially related, '
        'so they cannot substitute for repeated seeds. Native TQS and VVT-style '
        'attention initialization differ, and the change in construction order can '
        'also change the random initialization of later modules. TQS ran on one '
        'RTX 5090; VTNQS ran on two RTX 4090 GPUs. Rank sampling streams therefore '
        'differ. Timing is not a controlled speed comparison.\n'
    )
    report = '# Original TQS versus VTNQS\n\n'
    report += 'Question: does restoring the official masked-softmax TQS model improve energy under the same finite training budget? Lower energy is better.\n\n'
    report += md_table+'\n'
    report += (f'VTNQS minus TQS: {delta_tail:.8f} J/site for the last-10 training mean '
               f'and {delta_fresh:.8f} J/site for the fresh checkpoint estimate. '
               f'{tail_lower} has the lower last-10 mean; {fresh_lower} has the lower '
               'fresh checkpoint estimate.\n\n')
    report += '## Interpretation\n\n'
    report += (f'{early_lower} has the lower average training energy over updates 1–100. '
               'Early optimization and endpoint performance should be distinguished. '
               f'{conclusion} This is a '
               'descriptive result for these two configurations, not evidence of '
               'general superiority or a causal kernel-only effect.\n\n'+limitations)
    report += '\n## Claim candidates\n\n'
    report += (f'- Claim: {tail_lower} has the lower recorded last-10 mean.\n'
               '  - Evidence: both complete CSVs and fresh 100-sample evaluations.\n'
               f'  - Allowed wording: {tail_lower} reached the lower last-10 training mean in these recorded runs.\n'
               '  - Forbidden stronger wording: vicinity attention is universally better, or cannot hurt.\n'
               '  - Uncertainty: one seed, different initialization policies and GPU/process configurations.\n'
               '  - Next check: paired seeds on the same hardware with shared non-attention initialization.\n'
               '  - Decision: keep the descriptive claim; defer causal/general claims.\n')
    (output/'analysis-report.md').write_text(report)

    stats = '# Statistical appendix\n\n'+md_table+'\n'
    stats += ('- Comparison unit: an independently trained model; n=1 per method.\n'
              '- Each curve contains all 500 updates; no rows are excluded.\n'
              '- Last-10 temporal SD describes the last 10 dependent update estimates, not seed variability.\n'
              '- Fresh evaluation: 100 independent configurations from each fixed final model; '
              'reported bars are one estimated Monte Carlo standard error. They do not measure training variability.\n'
              '- No algorithm-level confidence interval or significance test is justified. '
              'No p-values, bootstrap over updates, or multiple-testing correction are used.\n'
              f'- Descriptive absolute effect, VTNQS minus TQS: last-10 {delta_tail:.8f}; '
              f'fresh estimate {delta_fresh:.8f} J/site. Relative percentages are not used for these negative energies.\n'
              '- Minimum noisy training values are not the primary performance metric.\n\n'+limitations)
    (output/'stats-appendix.md').write_text(stats)
    (output/'figure-catalog.md').write_text(
        '# Figure catalog\n\n'
        '## Energy comparison\n\n'
        'Purpose: compare optimization trajectories at the same update budget. '
        'All 500 raw estimates per method are shown lightly; solid curves are trailing '
        f'arithmetic means of up to 20 updates. {early_lower} has the lower first-100 '
        f'average, while {tail_lower} has the lower last-10 mean. {conclusion} '
        'No seed-level uncertainty is shown.\n\n'
        '## Fresh checkpoint comparison\n\n'
        'Purpose: compare independently sampled post-update-500 estimates rather than '
        'only pre-update training rows. Points are mean energy/site and bars are one MC '
        f'SEM from 100 fresh configurations. {fresh_lower} has the lower observed estimate. '
        'These intervals are conditional on the trained states and cannot establish '
        'a training-method significance claim.\n\n'
        'Both figures use spin-half Heisenberg units, one seed per model, and the '
        'same fixed physical/sample/optimizer settings. Hardware, process count and '
        'initialization differences are documented in the analysis report.\n'
    )
    (output/'comparison.json').write_text(json.dumps({
        'summary': table, 'matched_protocol_fields': matched_fields,
        'last10_delta_vtnqs_minus_tqs': delta_tail,
        'fresh_delta_vtnqs_minus_tqs': delta_fresh,
        'rows_used': [500, 500], 'rows_excluded': 0,
        'inference': 'descriptive only; one training run per model',
    }, indent=2))
    print(md_table)


if __name__ == '__main__':
    main()
